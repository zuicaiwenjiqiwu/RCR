#!/bin/bash
# Slurm spools this script elsewhere. The checkout must be on shared storage.
set -euo pipefail
cd -P -- "${SLURM_SUBMIT_DIR:?Use bash deploy/slurm/flyby/submit.sh}"
source deploy/slurm/common/common.sh
rcr_args "$@"
rcr_device
out=$(rcr_out)

cpus=${SLURM_CPUS_PER_TASK:-}
jobs=${RCR_JOBS:-$cpus}
threads=${RCR_THREADS:-$cpus}
retries=${RCR_RETRIES:-1}
if ! [[ $cpus =~ ^[1-9][0-9]{0,3}$ && $jobs =~ ^[1-9][0-9]{0,3}$ &&
        $threads =~ ^[1-9][0-9]{0,3}$ && $retries =~ ^[0-3]$ ]] ||
   (( jobs > cpus || threads > cpus )); then
    rcr_die "RCR_JOBS and RCR_THREADS must each be in 1..${cpus:-SLURM_CPUS_PER_TASK}; RCR_RETRIES must be in 0..3"
fi

# Scheduler end time is preferred; the submitter also passes the accepted request.
wall=${RCR_WALL_SECONDS:-7200}
[[ $wall =~ ^[1-9][0-9]{0,3}$ ]] && (( wall <= 7200 )) || rcr_die 'invalid RCR_WALL_SECONDS'
now=$(date +%s)
end=$(( now + wall ))
if [[ ${SLURM_JOB_END_TIME:-} =~ ^[1-9][0-9]{0,10}$ ]] && (( SLURM_JOB_END_TIME < end )); then
    end=$SLURM_JOB_END_TIME
fi

cmd=()
if [[ -z ${RCR_SIF:-} ]]; then
    # Preserve explicit overrides while letting offline bootstrap supply the defaults.
    if [[ -r runtime/env.sh ]]; then
        settings=(RCR_BLENDER RCR_FONT_SERIF RCR_FONT_SANS RCR_FONT_INDEX)
        saved=()
        for key in "${settings[@]}"; do
            if [[ -v $key ]]; then saved+=("$key=${!key}"); fi
        done
        source runtime/env.sh
        for setting in "${saved[@]}"; do export "$setting"; done
    fi
    python=${RCR_PYTHON:-.venv/bin/python}
else
    [[ -f $RCR_SIF && -r $RCR_SIF ]] || rcr_die 'RCR_SIF must be a readable local Apptainer image'
    [[ $PWD != *:* && $PWD != *,* ]] || rcr_die 'Apptainer bind path cannot contain colon or comma'
    python=${RCR_PYTHON:-python3}
    cmd=(apptainer exec --cleanenv --bind "$PWD:$PWD" --pwd "$PWD")
    if [[ ${RCR_DEVICE:-CPU} != CPU ]]; then
        cmd+=(--nv)
        if [[ -v CUDA_VISIBLE_DEVICES ]]; then
            export APPTAINERENV_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"
        fi
    fi
    cmd+=("$RCR_SIF")
fi

export RCR_DEVICE=${RCR_DEVICE:-CPU} RCR_BLENDER=${RCR_BLENDER:-blender}
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OPENCV_FOR_THREADS_NUM="$threads" PYTHONNOUSERSITE=1
unset PYTHONHOME PYTHONPATH
if [[ -n ${RCR_SIF:-} ]]; then
    for key in RCR_DEVICE RCR_BLENDER RCR_FONT_SERIF RCR_FONT_SANS RCR_FONT_INDEX RCR_NODE RCR_FFMPEG RCR_FFPROBE \
        OPENBLAS_NUM_THREADS MKL_NUM_THREADS OMP_NUM_THREADS NUMEXPR_NUM_THREADS OPENCV_FOR_THREADS_NUM PYTHONNOUSERSITE; do
        if [[ -v $key ]]; then export "APPTAINERENV_$key=${!key}"; fi
    done
fi
if [[ $RCR_DEVICE != CPU ]]; then
    printf 'CUDA_VISIBLE_DEVICES=%s\n' "${CUDA_VISIBLE_DEVICES-<unset>}"
    if command -v nvidia-smi >/dev/null; then
        nvidia-smi -L || true
        nvidia-smi --query-gpu=name,driver_version --format=csv || true
    fi
fi

cmd+=("$python" -u productions/flyby/cluster.py --mode "$1" --output "$out" --jobs "$jobs" --threads "$threads")
if (( $# == 2 )); then cmd+=(--frame "$((10#$2))"); fi
printf 'job=%s host=%s device=%s blender=%s\n' "${SLURM_JOB_ID:-unknown}" "$(hostname)" "$RCR_DEVICE" "$RCR_BLENDER"
printf '%q ' "${cmd[@]}"
printf '\n'

# Leave 30 s for Slurm cleanup. Atomic pipeline checkpoints survive preemption.
# Avoid scheduler-side auto-requeue; a new submission with the same RCR_OUTPUT
# continues only verified work.
for (( attempt=0; attempt<=retries; ++attempt )); do
    remaining=$(( end - $(date +%s) - 30 ))
    if (( remaining <= 0 )); then rc=124; break; fi
    printf '%s attempt %d/%d (%ss before checkpoint stop)\n' "$(date -Is)" "$((attempt+1))" "$((retries+1))" "$remaining"
    if timeout --signal=TERM --kill-after=10s "${remaining}s" "${cmd[@]}"; then exit 0; else rc=$?; fi
    printf 'render exited with status %d\n' "$rc" >&2
    if (( attempt == retries || rc == 2 || rc == 75 || rc >= 124 )); then break; fi
    sleep 5
done
if (( rc == 124 || rc == 137 )); then
    printf 'Stopped before/at time limit or received SIGKILL. See logs; resubmit this mode with RCR_OUTPUT=%s to reuse verified work.\n' "${out#"$PWD/"}" >&2
fi
exit "$rc"
