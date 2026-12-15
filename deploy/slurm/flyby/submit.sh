#!/bin/bash
# Run from the SJTU login node. Submit one job, never an array.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
cd -P -- .
source deploy/slurm/common/common.sh

(( $# > 0 )) || set -- single
rcr_args "$@"
rcr_device
mode=$1
time=${RCR_TIME:-02:00:00}
RCR_WALL_SECONDS=$(rcr_wall_seconds "$time")
out=$(rcr_out)
cpus=${RCR_CPUS:-2}
qos=${RCR_QOS-debug}
gres=${RCR_GRES-gpu:1}
dry=${RCR_DRY_RUN:-0}
[[ $cpus =~ ^[1-9][0-9]{0,3}$ ]] || rcr_die 'RCR_CPUS must be an integer in 1..9999'
[[ $dry == 0 || $dry == 1 ]] || rcr_die 'RCR_DRY_RUN must be 0 or 1'
[[ -z $gres || $gres =~ ^gpu(:[A-Za-z0-9_.-]+)?:1$ ]] || rcr_die 'RCR_GRES must be empty, gpu:1, or gpu:<cluster type>:1'
if [[ ${RCR_DEVICE:-CPU} != CPU && -z $gres ]]; then
    rcr_die 'CUDA/OPTIX requires one allocated GPU; check sinfo for the site GRES name'
fi
export RCR_WALL_SECONDS RCR_OUTPUT="${out#"$PWD/"}"

cmd=(sbatch --job-name="rcr-$mode" --nodes=1 --ntasks=1
     --partition="${RCR_PARTITION:-debuga100}" --time="$((RCR_WALL_SECONDS / 60))"
     --cpus-per-task="$cpus" --export=ALL --no-requeue
     --output="$out/logs/%x-%j.log")
[[ -z $qos ]] || cmd+=(--qos="$qos")
[[ -z $gres ]] || cmd+=(--gres="$gres")
[[ -z ${RCR_MEM:-} ]] || cmd+=(--mem="$RCR_MEM")
[[ -z ${RCR_ACCOUNT:-} ]] || cmd+=(--account="$RCR_ACCOUNT")
cmd+=(deploy/slurm/flyby/job.sh "$@")
printf '%q ' "${cmd[@]}"
printf '\n'
if [[ $dry == 1 ]]; then exit 0; fi
mkdir -p -- "$out/logs"
exec "${cmd[@]}"
