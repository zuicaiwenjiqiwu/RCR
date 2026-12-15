#!/bin/bash
set -euo pipefail
cd -P -- "${SLURM_SUBMIT_DIR:?submit via deploy/slurm/beyond_the_horizon/submit.sh}"
source deploy/slurm/common/common.sh
source deploy/slurm/beyond_the_horizon/args.sh
phase02_args "$@"
cpus=${SLURM_CPUS_PER_TASK:-1}
wall=${RCR_WALL_SECONDS:-7200}
retries=${RCR_RETRIES:-1}
[[ $cpus =~ ^[1-9][0-9]{0,3}$ && $wall =~ ^[1-9][0-9]{0,3}$ && $retries =~ ^[0-3]$ ]] &&
    ((wall<=7200)) || rcr_die 'invalid CPU, time or retry budget'
jobs=${RCR_JOBS:-$cpus}
threads=${RCR_THREADS:-$cpus}
[[ $jobs =~ ^[1-9][0-9]{0,2}$ && $threads =~ ^[1-9][0-9]{0,2}$ ]] &&
    ((jobs<=cpus && jobs<=128 && threads<=cpus && threads<=256)) || rcr_die "invalid job/thread count"
end=$(($(date +%s)+wall))
if [[ ${SLURM_JOB_END_TIME:-} =~ ^[1-9][0-9]{0,10}$ ]] && (( SLURM_JOB_END_TIME < end )); then
    end=$SLURM_JOB_END_TIME
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENCV_IO_ENABLE_OPENEXR=1
export OPENCV_FOR_THREADS_NUM=$cpus PYTHONNOUSERSITE=1 RCR_DEVICE=${RCR_DEVICE:-CPU}
export RCR_CL_DEVICE=gpu PYOPENCL_NO_CACHE=1
unset PYTHONHOME PYTHONPATH
cmd=()
if [[ -n ${RCR_SIF:-} ]]; then
    [[ -r $RCR_SIF && -f $RCR_SIF && $PWD != *:* && $PWD != *,* ]] || rcr_die 'invalid container or bind path'
    cmd=(apptainer exec --cleanenv --bind "$PWD:$PWD" --pwd "$PWD")
    if [[ $backend == opencl || $RCR_DEVICE != CPU ]]; then cmd+=(--nv); fi
    for key in CUDA_VISIBLE_DEVICES RCR_DEVICE RCR_CL_DEVICE RCR_BLENDER RCR_FFMPEG RCR_FFPROBE RCR_FONT_SANS RCR_FONT_SERIF RCR_FONT_INDEX RCR_FONT_MONO RCR_CL_MATCH OPENBLAS_NUM_THREADS OMP_NUM_THREADS MKL_NUM_THREADS OPENCV_IO_ENABLE_OPENEXR OPENCV_FOR_THREADS_NUM PYTHONNOUSERSITE PYOPENCL_NO_CACHE SLURM_JOB_ID SLURM_CPUS_PER_TASK RCR_ALLOC_GPU; do
        if [[ -v $key ]]; then export "APPTAINERENV_$key=${!key}"; fi
    done
    cmd+=("$RCR_SIF")
else
    if [[ -z ${RCR_PYTHON:-} && -r runtime/env.sh ]]; then source runtime/env.sh; fi
fi
cmd+=("${RCR_PYTHON:-python3}" -u -m deploy.slurm.beyond_the_horizon.monitor --output "$out")
# Probe the executor actually allocated to this job, not the login node.
if [[ $backend == opencl && $1 != parity && $1 != encode && $1 != plan && ( $stage != composite || $1 == field ) ]]; then
    budget=$((end-$(date +%s)-30))
    ((budget>0)) || exit 124
    timeout --signal=TERM --kill-after=10s "${budget}s" "${cmd[@]}" \
        --module engines.kerr_infall.backends.parity -- --output "$out/parity-${SLURM_JOB_ID:-local}.json" --require "$precision"
fi
if [[ $1 == parity ]]; then
    cmd+=(--module engines.kerr_infall.backends.parity -- --output "$out/parity.json" --require "$precision")
elif [[ $1 == field ]]; then
    cmd+=(--module engines.kerr_infall.backends.lightfield -- --output "$out" --backend "$backend" --precision "$precision" --event "$2" --faces)
else
    cmd+=(--module productions.beyond_the_horizon.render -- "${args[@]}" --jobs "$jobs" --threads "$threads")
fi
for (( a=0; a<=retries; ++a )); do
    budget=$((end-$(date +%s)-30))
    if (( budget<=0 )); then exit 124; fi
    echo "attempt $((a+1))/$((retries+1)), budget=$budget s, backend=$backend, profile=$profile"
    if RCR_ATTEMPT=$a APPTAINERENV_RCR_ATTEMPT=$a timeout --signal=TERM --kill-after=10s "${budget}s" "${cmd[@]}"; then exit 0; else rc=$?; fi
    if (( a == retries || rc == 2 || rc == 75 || rc >= 124 )); then break; fi
    sleep 2
done
echo "status=$rc; check logs and resubmit identical profile/range for verified resume" >&2
exit "$rc"
