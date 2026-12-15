# Source this from the RCR root AFTER activating the Conda environment on
# 思源一号. This file only exports settings; it does not submit anything.
if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    printf 'Run: source deploy/slurm/beyond_the_horizon/spherical-env.sh\n' >&2
    exit 2
fi
if [[ -z ${CONDA_PREFIX:-} || ! -x $CONDA_PREFIX/bin/python ]]; then
    printf 'Activate the RCR Conda environment before sourcing this file.\n' >&2
    return 2
fi
export RCR_PYTHON="$CONDA_PREFIX/bin/python"
export RCR_FFMPEG="$CONDA_PREFIX/bin/ffmpeg" RCR_FFPROBE="$CONDA_PREFIX/bin/ffprobe"
export RCR_BLENDER="${RCR_BLENDER:-$HOME/software/blender/blender-4.5.17-linux-x64/blender}"
export RCR_FONT_SANS="${RCR_FONT_SANS:-/usr/share/fonts/google-droid/DroidSansFallback.ttf}"
export RCR_FONT_SERIF="${RCR_FONT_SERIF:-$RCR_FONT_SANS}" RCR_FONT_INDEX="${RCR_FONT_INDEX:-0}"
export OPENCV_IO_ENABLE_OPENEXR=1
export RCR_CABIN=spherical RCR_CONFIG=productions/beyond_the_horizon/configs/natural_gaze.json
export RCR_PROFILE=test RCR_BACKEND=opencl RCR_PRECISION=fp64 RCR_DEVICE=CUDA RCR_CL_DEVICE=gpu
export RCR_PARTITION=debuga100 RCR_QOS=debug RCR_GRES=gpu:1
export RCR_CPUS=8 RCR_THREADS=8 RCR_JOBS=4 RCR_MEM=32G RCR_TIME=00:30:00 RCR_STAGE=all
export RCR_OUTPUT=output/horizon-spherical-test
