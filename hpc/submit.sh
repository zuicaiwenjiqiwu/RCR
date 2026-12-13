#!/bin/bash
# Run from the Siyuan login node. Submit exactly one job, never a job array.
set -euo pipefail
cd "$(dirname "$0")/.."

usage() {
    echo 'Usage: bash hpc/submit.sh [single [0..479] | proof | full]' >&2
    exit 2
}
mode=${1:-single}
case "$mode" in
    single)
        (( $# <= 2 )) || usage
        if (( $# == 2 )); then
            [[ $2 =~ ^[0-9]{1,3}$ ]] && (( 10#$2 <= 479 )) || usage
        fi ;;
    proof|full) (( $# == 1 )) || usage ;;
    *) usage ;;
esac

# SJTU's GPU guide lists 2 h, the partition overview lists 20 min.
# Check sinfo -p debuga100 -o '%P %l %G' and set RCR_TIME if needed.
out=${RCR_OUTPUT:-output/hpc-test}
[[ $out == output/?* && $out != *..* && $out != *%* ]] || usage
export RCR_OUTPUT="$out"
qos=${RCR_QOS-debug}
gres=${RCR_GRES-gpu:1}
cmd=(sbatch --job-name="rcr-$mode" --nodes=1 --ntasks=1
     --partition="${RCR_PARTITION:-debuga100}" --time="${RCR_TIME:-02:00:00}"
     --cpus-per-task="${RCR_CPUS:-2}" --export=ALL
     --output="$out/logs/%x-%j.log")
if [[ -n $qos ]]; then cmd+=(--qos="$qos"); fi
if [[ -n $gres ]]; then cmd+=(--gres="$gres"); fi
cmd+=(hpc/job.sh "$mode" "${@:2}")
printf '%q ' "${cmd[@]}"
printf '\n'
if [[ ${RCR_DRY_RUN:-0} == 1 ]]; then exit 0; fi
mkdir -p "$out/logs"
exec "${cmd[@]}"
