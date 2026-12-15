#!/usr/bin/env bash
# From the activated RCR root. Only --submit may enqueue one short diagnostic.
set -euo pipefail
[[ -f experiments/binary_black_hole/production_aa/run.py ]] || exit 2
case "${1:---dry-run}" in
  --dry-run|--submit)
    cmd=(sbatch --job-name=rcr-e46 --nodes=1 --ntasks=1 --cpus-per-task=4
         --mem=8G --time=00:15:00 --partition=debuga100 --qos=debug --gres=gpu:1
         --no-requeue --export=ALL --output=output/e46/%x-%j.log
         deploy/slurm/binary_black_hole/e46.sh --allocated)
    printf '%q ' "${cmd[@]}"; printf '\n'
    if [[ "${1:-}" == --submit ]]; then
      mkdir -p output/e46
      "${cmd[@]}"
    fi ;;
  --allocated)
    : "${SLURM_JOB_ID:?Allocation required}"
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    out="output/e46/$SLURM_JOB_ID"
    mkdir -p output/e46
    mkdir "$out"
    # E39 is a prerequisite, not an RTX timing extrapolation.
    bash deploy/slurm/binary_black_hole/e39.sh --allocated
    python -m experiments.binary_black_hole.production_aa.run "$out/wide" \
      --match A100 --mig --width 256 --times 450 898 --step .125 --budget 80 ;;
  *) exit 2 ;;
esac
