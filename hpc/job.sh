#!/bin/bash
# Slurm spools this script elsewhere. Use the shared project directory.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Use bash hpc/submit.sh}"
cpus=${SLURM_CPUS_PER_TASK:?}
jobs=${RCR_JOBS:-$cpus}
threads=${RCR_THREADS:-$cpus}
retries=${RCR_RETRIES:-1}
if ! [[ $jobs =~ ^[1-9][0-9]*$ && $threads =~ ^[1-9][0-9]*$ && $retries =~ ^[0-3]$ ]] ||
   (( jobs > cpus || threads > cpus )); then
    echo "RCR_JOBS and RCR_THREADS must each be in 1..$cpus, RCR_RETRIES in 0..3" >&2
    exit 2
fi
export RCR_DEVICE=${RCR_DEVICE:-CPU} RCR_BLENDER=${RCR_BLENDER:-blender}
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
case "$RCR_DEVICE" in
    CPU|CUDA|OPTIX) ;;
    *) echo 'RCR_DEVICE must be CPU, CUDA or OPTIX' >&2; exit 2 ;;
esac

export OPENCV_FOR_THREADS_NUM="$threads"
if [[ $RCR_DEVICE != CPU ]] && command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=name,driver_version --format=csv || true
fi
cmd=()
python=${RCR_PYTHON:-.venv/bin/python}
if [[ -n ${RCR_SIF:-} ]]; then
    python=${RCR_PYTHON:-python3}
    cmd=(apptainer exec --bind "$PWD:$PWD" --pwd "$PWD"
         --env "RCR_DEVICE=$RCR_DEVICE" --env "RCR_BLENDER=$RCR_BLENDER")
    if [[ $RCR_DEVICE != CPU ]]; then cmd+=(--nv); fi
    cmd+=("$RCR_SIF")
fi
cmd+=("$python" -u tools/short/cluster.py --mode "$1" --output "${RCR_OUTPUT:-output/hpc-test}"
      --jobs "$jobs" --threads "$threads")
if (( $# == 2 )); then cmd+=(--frame "$2"); fi

echo "job=$SLURM_JOB_ID host=$(hostname) device=$RCR_DEVICE blender=$RCR_BLENDER"
printf '%q ' "${cmd[@]}"
printf '\n'
# Each attempt reuses completed work in the same output directory.
for (( attempt=0; attempt<=retries; ++attempt )); do
    echo "$(date -Is) attempt $((attempt+1))/$((retries+1))"
    if "${cmd[@]}"; then exit 0; else rc=$?; fi
    echo "cluster.py exited with status $rc" >&2
    if (( attempt == retries || rc == 2 || rc >= 126 )); then exit "$rc"; fi
    sleep 5
done
