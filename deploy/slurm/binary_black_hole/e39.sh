#!/usr/bin/env bash
# From the repository root, activate the desired Python environment first.
# No allocation or submission without the explicit --submit switch.
set -euo pipefail
if [[ ! -f experiments/binary_black_hole/analytic_optics/run.py ]]; then
  echo 'Run from RCR repository root.' >&2
  exit 2
fi
case "${1:---dry-run}" in
  --dry-run|--submit)
    cmd=(sbatch --job-name=rcr-e39 --nodes=1 --ntasks=1 --cpus-per-task=4
         --mem=8G --time=00:15:00 --partition=debuga100 --qos=debug --gres=gpu:1
         --no-requeue --export=ALL --output=output/e39/%x-%j.log
         deploy/slurm/binary_black_hole/e39.sh --allocated)
    printf '%q ' "${cmd[@]}"; printf '\n'
    if [[ "${1:-}" == --submit ]]; then
      mkdir -p output/e39
      "${cmd[@]}"
    fi
    ;;
  --allocated)
    : "${SLURM_JOB_ID:?Requires an allocated GPU job}"
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    out="output/e39/$SLURM_JOB_ID"
    mkdir -p "$out"
    python - <<'PY'
import pyopencl as cl
from engines.binary_black_hole.backends.opencl.normalized import runtime
dev=runtime("gpu","A100","fp64","analytic")[1]
print("Selected:",dev.name,dev.driver_version,"global bytes:",dev.global_mem_size)
if "MIG" not in dev.name.upper() or not 4*(1<<30)<=dev.global_mem_size<=6*(1<<30):
    raise SystemExit("Expected an A100 MIG 1g.5gb device; refuse unrelated board")
PY
    for model in v1 wide; do
      python -m experiments.binary_black_hole.analytic_optics.run "$out/$model" \
        --device gpu --match A100 --model "$model" --n 32 --budget 160 --step .25 --repeat 3
    done
    python - "$out" <<'PY'
from pathlib import Path
import json, sys
out=Path(sys.argv[1])
for model in ("v1","wide"):
    data=json.loads((out/model/"validation.json").read_text())
    if not data["validated_analytic64"] or not data["results"]["central64"]["reference_gate_passed"]:
        raise SystemExit(f"Failed {model} parity; inspect validation.json")
    samples=data["results"]["analytic64"]["opencl"]
    if not all(s["device_type"]=="gpu" and "A100" in s["device"] for s in samples):
        raise SystemExit("Missing A100 execution evidence")
    print(model,"warm kernel s:",[s["kernel_s"] for s in samples[1:]],
          "warm wall s:",[s["wall_s"] for s in samples[1:]])
PY
    ;;
  *) echo 'Usage: e39.sh [--dry-run|--submit]' >&2; exit 2;;
esac
