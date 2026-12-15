#!/bin/bash
# Exercise the exact launch arguments and failure propagation without Slurm/GPU.
set -euo pipefail
# Keep mocked launches hermetic, including when runtime/env.sh is sourced.
for name in "${!RCR_@}"; do unset "$name"; done
unset SLURM_JOB_END_TIME
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
sandbox=$(mktemp -d)
trap 'rm -rf -- "$sandbox"' EXIT
repo="$sandbox/checkout with space"
mkdir -p -- "$repo"/{deploy/slurm/common,deploy/slurm/flyby,runtime,productions/flyby} "$sandbox/bin"
cp -- "$root"/deploy/slurm/flyby/{submit,job}.sh "$repo/deploy/slurm/flyby/"
cp "$root/deploy/slurm/common/common.sh" "$repo/deploy/slurm/common/"
cd -- "$repo"
for file in "$root"/deploy/slurm/flyby/*.sh; do bash -n "$file"; done
export RCR_DRY_RUN=1 RCR_CPUS=2
check_error() {
    local expected=$1 rc=0
    shift
    "$@" >"$sandbox/log" 2>&1 || rc=$?
    if (( rc != expected )); then
        cat "$sandbox/log" >&2
        printf 'expected status %s, got %s\n' "$expected" "$rc" >&2
        exit 1
    fi
}

bash deploy/slurm/flyby/submit.sh | grep -F -- 'deploy/slurm/flyby/job.sh single'
RCR_TIME=20 RCR_DEVICE=CUDA RCR_GRES=gpu:a100_1g.5gb:1 bash deploy/slurm/flyby/submit.sh proof |
    grep -E -- '--time=20 .*--gres=gpu:a100_1g\.5gb:1 deploy/slurm/flyby/job\.sh proof'
bash deploy/slurm/flyby/submit.sh full | grep -F -- 'deploy/slurm/flyby/job.sh full'
[[ ! -e output ]]
check_error 2 bash deploy/slurm/flyby/submit.sh single 480
check_error 2 bash deploy/slurm/flyby/submit.sh full 330
check_error 2 env RCR_TIME=02:00:01 bash deploy/slurm/flyby/submit.sh full
check_error 2 env RCR_OUTPUT=output/../escaped bash deploy/slurm/flyby/submit.sh full
check_error 2 env RCR_DEVICE=CUDA RCR_GRES= bash deploy/slurm/flyby/submit.sh proof
mkdir output
if [[ $(uname) == MINGW* ]]; then
    echo 'SKIP Linux directory symlink escape test on Git for Windows'
else
    ln -s -- "$sandbox" output/escaped
    check_error 2 env RCR_OUTPUT=output/escaped bash deploy/slurm/flyby/submit.sh full
fi

cat > runtime/env.sh <<'SETTINGS'
export RCR_BLENDER=/runtime/blender RCR_FONT_SERIF=/runtime/serif
SETTINGS
cat > "$sandbox/bin/python-stub" <<'PY'
#!/bin/bash
set -euo pipefail
case "${MOCK_CASE:?}" in
    retry)
        [[ $* == *'--mode single'*'--jobs 2 --threads 2 --frame 9' ]]
        [[ $RCR_BLENDER == /explicit/blender && $RCR_FONT_SERIF == /runtime/serif ]]
        if [[ ! -f runtime/retried ]]; then touch runtime/retried; exit 1; fi ;;
    setup) exit 2 ;;
    lock) exit 75 ;;
    timeout) exec sleep 10 ;;
esac
PY
cat > "$sandbox/bin/apptainer" <<'APPTAINER'
#!/bin/bash
set -euo pipefail
[[ $* == 'exec --cleanenv --bind '* && $* == *' --nv '* &&
   $* == *' python3 -u productions/flyby/cluster.py --mode proof '* ]]
[[ $APPTAINERENV_CUDA_VISIBLE_DEVICES == MIG-test &&
   $APPTAINERENV_RCR_DEVICE == CUDA && $APPTAINERENV_RCR_NODE == /usr/bin/node ]]
APPTAINER
chmod +x -- "$sandbox/bin/"*
export PATH="$sandbox/bin:$PATH" SLURM_SUBMIT_DIR="$repo" SLURM_CPUS_PER_TASK=2 RCR_RETRIES=1
export RCR_PYTHON="$sandbox/bin/python-stub" RCR_BLENDER=/explicit/blender
check_error 0 env MOCK_CASE=retry bash deploy/slurm/flyby/job.sh single 009
grep -F 'attempt 2/2' "$sandbox/log"
check_error 2 env MOCK_CASE=setup bash deploy/slurm/flyby/job.sh full
if grep -Fq 'attempt 2/2' "$sandbox/log"; then exit 1; fi
check_error 75 env MOCK_CASE=lock bash deploy/slurm/flyby/job.sh full
if grep -Fq 'attempt 2/2' "$sandbox/log"; then exit 1; fi
check_error 124 env MOCK_CASE=timeout RCR_WALL_SECONDS=31 bash deploy/slurm/flyby/job.sh full
grep -F 'resubmit this mode' "$sandbox/log"
check_error 2 env RCR_JOBS=3 bash deploy/slurm/flyby/job.sh proof
touch runtime/test.sif
check_error 0 env -u RCR_PYTHON RCR_SIF=runtime/test.sif RCR_DEVICE=CUDA RCR_NODE=/usr/bin/node \
    CUDA_VISIBLE_DEVICES=MIG-test bash deploy/slurm/flyby/job.sh proof
echo 'Slurm launcher dry-runs and simulated jobs passed.'
