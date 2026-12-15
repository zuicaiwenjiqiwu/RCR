#!/bin/bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
if [[ ${RCR_DRY_RUN:-0} == 1 ]]; then
    python -m productions.cold_blue.rendering.cold_hpc --validate-only --poses productions/cold_blue/configs/camera-poses.json --out output/productions/cold_blue/slurm/frames
    echo "sbatch --parsable -p 64c512g -N 1 -n 1 -c 16 --mem=32G --time=02:00:00 deploy/slurm/cold_blue/full-job.sh"
    exit 0
fi
command -v sbatch >/dev/null
command -v ffmpeg >/dev/null || { echo 'Missing FFmpeg: load the same FFmpeg used by RCR-spherical-hpc, then retry.' >&2; exit 1; }
command -v ffprobe >/dev/null || { echo 'Missing FFprobe; add your FFmpeg bin directory to PATH.' >&2; exit 1; }
enc="$(ffmpeg -hide_banner -encoders 2>/dev/null)"
grep -q libx264 <<< "$enc" || { echo 'The selected FFmpeg does not include libx264.' >&2; exit 1; }
python -c 'import numpy, scipy, PIL'
python -m productions.cold_blue.rendering.cold_hpc --validate-only --poses productions/cold_blue/configs/camera-poses.json --out output/productions/cold_blue/slurm/frames
mkdir -p output/productions/cold_blue/slurm/logs
sbatch --parsable -p 64c512g -N 1 -n 1 -c 16 --mem=32G --time=02:00:00 \
  --job-name=throat-full --output='output/productions/cold_blue/slurm/logs/%x-%j.log' deploy/slurm/cold_blue/full-job.sh
