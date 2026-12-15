#!/bin/bash
set -euo pipefail
cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
source deploy/slurm/common/common.sh
source deploy/slurm/beyond_the_horizon/args.sh
phase02_args "$@"
cpus=${RCR_CPUS:-8}
mem=${RCR_MEM:-32G}
gres=${RCR_GRES-gpu:1}
wall=$(rcr_wall_seconds "${RCR_TIME:-02:00:00}")
[[ $cpus =~ ^[1-9][0-9]{0,3}$ ]] || rcr_die 'invalid RCR_CPUS'
[[ -z $gres || $gres =~ ^gpu(:[A-Za-z0-9_.-]+)?:1$ ]] || rcr_die 'only one GPU per job'
[[ -n $gres || ( $backend == cpu && ${RCR_DEVICE:-CPU} == CPU ) ]] || rcr_die 'GPU allocation required'
[[ ${RCR_DRY_RUN:-0} =~ ^[01]$ ]] || rcr_die 'invalid RCR_DRY_RUN'
export RCR_WALL_SECONDS=$wall RCR_ALLOC_GPU=0
cmd=(sbatch --job-name="horizon-$1" --nodes=1 --ntasks=1 --cpus-per-task="$cpus" --mem="$mem"
     --partition="${RCR_PARTITION:-debuga100}" --qos="${RCR_QOS:-debug}" --time="$((wall/60))"
     --no-requeue --export=ALL --output="$out/logs/%x-%j.log")
if [[ -n $gres ]]; then cmd+=(--gres="$gres"); export RCR_ALLOC_GPU=1; fi
[[ -z ${RCR_ACCOUNT:-} ]] || cmd+=(--account="$RCR_ACCOUNT")
cmd+=(deploy/slurm/beyond_the_horizon/job.sh "$@")
printf '%q ' "${cmd[@]}"; printf '\n'
if [[ ${RCR_DRY_RUN:-0} == 1 ]]; then exit 0; fi
mkdir -p -- "$out/logs"
exec "${cmd[@]}"
