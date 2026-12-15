# Shared validation for the login-node submitter and the spooled Slurm job.
rcr_die() { printf 'RCR: %s\n' "$*" >&2; exit 2; }

rcr_args() {
    local frame=${2:-}
    case "${1:-}" in
        single)
            (( $# <= 2 )) || rcr_usage
            if (( $# == 2 )); then
                [[ $frame =~ ^[0-9]{1,3}$ ]] && (( 10#$frame < 480 )) || rcr_usage
            fi ;;
        proof|full) (( $# == 1 )) || rcr_usage ;;
        *) rcr_usage ;;
    esac
}

rcr_usage() { rcr_die 'usage: bash deploy/slurm/flyby/submit.sh [single [0..479] | proof | full]'; }

# Keep outputs under checkout/output, including through existing symlinks.
# The normalized, absolute path also works when the job is a Slurm spool copy.
rcr_out() {
    local out=${RCR_OUTPUT:-output/hpc-test} resolved parent
    [[ $out =~ ^output/[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)*$ &&
       /${out}/ != */../* && /${out}/ != */./* ]] ||
        rcr_die 'RCR_OUTPUT must be a relative subdirectory of output/ (letters, digits, dot, underscore, hyphen)'
    parent=$PWD/output
    [[ ! -L $parent ]] || rcr_die 'refusing a symlink at output/'
    resolved=$(realpath -m -- "$out") || rcr_die "cannot resolve $out"
    [[ $resolved == "$parent/"?* ]] || rcr_die "output escapes $parent"
    printf '%s\n' "$resolved"
}

rcr_device() {
    case "${RCR_DEVICE:-CPU}" in
        CPU|CUDA|OPTIX) ;;
        *) rcr_die 'RCR_DEVICE must be CPU, CUDA or OPTIX' ;;
    esac
}

rcr_wall_seconds() {
    local slurm_time=$1 s
    # Accept HH:MM:SS or an integer number of minutes; Slurm rounds up a minute.
    if [[ $slurm_time =~ ^([0-9]{1,2}):([0-5][0-9]):([0-5][0-9])$ ]]; then
        s=$(( 10#${BASH_REMATCH[1]} * 3600 + 10#${BASH_REMATCH[2]} * 60 + 10#${BASH_REMATCH[3]} ))
    elif [[ $slurm_time =~ ^[0-9]{1,3}$ ]]; then
        s=$(( 10#$slurm_time * 60 ))
    else
        rcr_die 'RCR_TIME must be HH:MM:SS or an integer number of minutes'
    fi
    (( s >= 60 && s <= 7200 )) || rcr_die 'RCR_TIME must be between 1 minute and 2 hours'
    printf '%s\n' "$(( (s + 59) / 60 * 60 ))"
}
