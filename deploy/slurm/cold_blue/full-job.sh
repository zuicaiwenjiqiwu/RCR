#!/bin/bash
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -u -m productions.cold_blue.rendering.cold_hpc --poses productions/cold_blue/configs/camera-poses.json --out output/productions/cold_blue/slurm/frames --workers "$SLURM_CPUS_PER_TASK"
python -u -m productions.cold_blue.composition.cold_encode output/productions/cold_blue/slurm/frames output/productions/cold_blue/slurm/Beyond-the-Throat-1080p.mp4
