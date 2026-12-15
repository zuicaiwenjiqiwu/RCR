#!/usr/bin/env bash
# Activate a Python 3.11+ environment (numpy/scipy/Pillow/pyopencl) and put FFmpeg
# with libx264 + ffprobe on PATH before submitting from the repository root.
set -euo pipefail
if [[ ! -f experiments/binary_black_hole/film_pipeline/run.py ]]; then
  echo 'Run this from the RCR repository root.' >&2; exit 2
fi
action="${1:---dry-run}"
out="${2:-output/rcr-round6-preview}"
mode="${3:-full}"
width="${RCR_E49_WIDTH:-256}"
step="${RCR_E49_STEP:-0.25}"
budget="${RCR_E49_BUDGET:-80}"
case "$mode" in
  full) partition=a100; qos=(); cpus=16; memory=128G; mins="${RCR_E49_LIMIT:-02:00:00}";;
  smoke) partition=debuga100; qos=(--qos=debug); cpus=4; memory=8G; mins=00:15:00;;
  *) echo 'Mode must be full or smoke.' >&2; exit 2;;
esac
start="${RCR_E49_START:-0}"
stop="${RCR_E49_STOP:-960}"
if [[ "$mode" == smoke ]]; then
  start=719; stop=722
fi
case "$action" in
  --dry-run|--submit)
    cmd=(sbatch --job-name="rcr-e49-$mode" --partition="$partition" "${qos[@]}"
         --nodes=1 --ntasks=1 --cpus-per-task="$cpus" --mem="$memory" --gres=gpu:1
         --time="$mins" --no-requeue --export=ALL --output="$out/slurm-%j.log"
         deploy/slurm/binary_black_hole/e49.sh --allocated "$out" "$mode")
    printf '%q ' "${cmd[@]}"; printf '\n'
    if [[ "$action" == --submit ]]; then mkdir -p "$out"; "${cmd[@]}"; fi
    ;;
  --allocated)
    : "${SLURM_JOB_ID:?Requires Slurm allocation}"
    [[ "${SLURM_JOB_PARTITION:-}" == "$partition" ]] || { echo 'Wrong Slurm partition.' >&2; exit 2; }
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    python - <<'PY'
import pyopencl as cl
devices=[d for p in cl.get_platforms() for d in p.get_devices() if d.type&cl.device_type.GPU and "A100" in d.name]
if len(devices)!=1 or "cl_khr_fp64" not in devices[0].extensions.split():
    raise SystemExit("Need exactly one allocated A100 OpenCL device with FP64")
print(devices[0].name, devices[0].driver_version, devices[0].global_mem_size, flush=True)
PY
    opts=()
    if [[ "$mode" == full && "$stop" == 960 ]]; then
      command -v ffmpeg; command -v ffprobe
      opts+=(--encode)
    fi
    echo "Slurm job=$SLURM_JOB_ID frames=[$start,$stop)"
    python -m experiments.binary_black_hole.film_pipeline.run "$out" --match A100 \
      --width "$width" --step "$step" --budget "$budget" --start "$start" --stop "$stop" "${opts[@]}"
    ;;
  *) echo 'Usage: e49.sh [--dry-run|--submit] [out] [full|smoke]' >&2; exit 2;;
esac
