#!/bin/bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec python -u -m productions.cold_blue.rendering.cold_hpc --workers "${SLURM_CPUS_PER_TASK:-8}" "$@"
