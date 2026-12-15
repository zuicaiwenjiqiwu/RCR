# Source after deploy/slurm/common/common.sh. All numeric ranges are zero-based, half-open.
phase02_args() {
    local mode=${1:-} n=1080
    local cabin=${RCR_CABIN:-three-port} config
    case $cabin in three-port|panoramic|spherical) :;; *) rcr_die "invalid cabin";; esac
    profile=${RCR_PROFILE:-test}
    backend=${RCR_BACKEND:-cpu}
    precision=${RCR_PRECISION:-fp64}
    stage=${RCR_STAGE:-all}
    case $profile in smoke|draft|preview) n=540;; test|final) :;; *) rcr_die "invalid profile";; esac
    case $stage in all|physics|composite) :;; *) rcr_die "invalid stage";; esac
    case $backend in cpu|opencl) :;; *) rcr_die "invalid backend";; esac
    case $precision in fp32|mixed|fp64) :;; *) rcr_die "invalid precision";; esac
    [[ $backend != cpu || $precision == fp64 ]] || rcr_die 'CPU reference uses FP64'
    [[ $backend != opencl || ${RCR_CL_DEVICE:-gpu} == gpu ]] || rcr_die 'Use GPU for Slurm OpenCL; PoCL only for local validation'
    export RCR_OUTPUT=${RCR_OUTPUT:-output/horizon-$profile-$backend-$precision}
    out=$(rcr_out)
    args=(--profile "$profile" --output "$out" --backend "$backend" --precision "$precision" --stage "$stage" --cabin "$cabin")
    # Submit and worker both run from the repository root. The absolute path
    # is valid natively and in the container through the identical root bind.
    if [[ -n ${RCR_CONFIG:-} ]]; then
        config=$(realpath -e -- "$RCR_CONFIG") || rcr_die 'RCR_CONFIG does not exist'
        [[ $config == "$PWD/"*.json && -f $config && -r $config ]] ||
            rcr_die 'RCR_CONFIG must be a readable JSON file inside the checked-out repository'
        args+=(--config "$config")
    fi
    case $mode in
        single)
            (( $# == 2 )) && [[ $2 =~ ^[0-9]{1,4}$ ]] && (( 10#$2 < n )) || rcr_die "single requires frame from 0 to $((n-1))"
            args+=(--mode single --frame "$((10#$2))");;
        range)
            (( $# == 3 )) && [[ $2 =~ ^[0-9]{1,4}$ && $3 =~ ^[0-9]{1,4}$ ]] &&
                (( 10#$2 < 10#$3 && 10#$3 <= n )) || rcr_die 'range requires inclusive start and exclusive end'
            args+=(--mode full --start "$((10#$2))" --end "$((10#$3))");;
        proof|full|encode|plan) (( $# == 1 )) || rcr_die "unexpected arguments"; args+=(--mode "$mode");;
        field)
            (( $# == 2 )) && [[ $2 =~ ^(exterior|horizon|interior)$ ]] || rcr_die 'field requires exterior, horizon or interior';;
        parity) (( $# == 1 )) && [[ $backend == opencl ]] || rcr_die 'parity requires RCR_BACKEND=opencl';;
        *) rcr_die 'usage: single N | range START END | proof | full | encode | plan | parity | field EVENT';;
    esac
    rcr_device
}
