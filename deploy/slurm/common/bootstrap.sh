#!/usr/bin/env bash
# Run once in a writable checkout. No system packages, npm or networked pip.
set -euo pipefail
die() { printf 'bootstrap: %s\n' "$*" >&2; exit 1; }
mode=${1:-install}
case "$mode" in install|--offline|--download-only) ;; *) die "usage: bash deploy/slurm/common/bootstrap.sh [--download-only|--offline]" ;; esac
[[ $# -le 1 ]] || die "too many arguments"
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd -P)
rt="$root/runtime"
cache=${RCR_CACHE:-$rt/downloads}
mkdir -p "$cache"
cache=$(cd "$cache" && pwd -P)
if [[ $mode != --download-only ]]; then
    [[ $(uname -sm) == "Linux x86_64" ]] || die "requires x86_64 Linux"
    libc=$(getconf GNU_LIBC_VERSION 2>/dev/null) || die "requires glibc 2.28 or newer"
    [[ $libc =~ ^glibc\ ([0-9]+)\.([0-9]+)$ ]] &&
        (( BASH_REMATCH[1] > 2 || (BASH_REMATCH[1] == 2 && BASH_REMATCH[2] >= 28) )) ||
        die "requires glibc 2.28 or newer, found $libc"
    unset PYTHONHOME PYTHONPATH
    py=${PYTHON:-python3.11}
    "$py" -c 'import sys, venv, ensurepip; assert sys.version_info[:2] == (3,11) and sys.implementation.name == "cpython"' ||
        die "set PYTHON to CPython 3.11 with venv and ensurepip"
fi

check() {
    local digest
    digest=$(sha256sum < "$1") && [[ ${digest%% *} == "$2" ]]
}
fetch() {
    local url=$1 hash=$2 name=${3:-${1##*/}}
    local path="$cache/$name"
    if [[ -f $path ]] && check "$path" "$hash"; then return; fi
    [[ $mode != --offline ]] || die "missing or invalid: $path"
    printf 'Fetching %s\n' "$name"
    if ! curl -fLsS --proto '=https' --retry 4 --connect-timeout 30 -o "$path.part" "$url"; then
        rm -f -- "$path.part"
        die "download failed for $name; try staging the cache from an internet-connected host"
    fi
    if ! check "$path.part" "$hash"; then
        rm -f -- "$path.part"
        die "SHA-256 mismatch: $name"
    fi
    mv -f "$path.part" "$path"
}
node=node-v22.24.0-linux-x64
blender=blender-4.5.17-linux-x64
fetch "https://nodejs.org/dist/v22.24.0/$node.tar.xz" d97f6cf3dcda8aac8401ffc168b0e6b6debb387a10816752e40e4bc88de33fa2
blender_base=${RCR_BLENDER_MIRROR:-https://mirror.blender.org/release/Blender4.5}
fetch "${blender_base%/}/$blender.tar.xz" b7d09d1aa7c346fed1e56390e815dbf1589d47324734fbad9e2007fe75ca0b8d

# Daily builds expire. Cache both release metadata and archive for offline reuse.
ffbase=https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/latest
ff=ffmpeg-n8.1-latest-linux64-gpl-8.1.tar.xz
manifest="$cache/checksums.sha256"
ffhash() { awk -v f="$ff" '$2==f || $2=="*" f {print $1; exit}' "$manifest"; }
if [[ $mode != --offline ]] && { [[ ! -f $manifest || ! -f $cache/$ff ]] || ! check "$cache/$ff" "$(ffhash)"; }; then
    curl -fLsS --proto '=https' --retry 4 --connect-timeout 30 -o "$manifest.part" "$ffbase/checksums.sha256"
    mv -f "$manifest.part" "$manifest"
fi
[[ -f $manifest ]] || die "missing $manifest"
hash=$(ffhash)
[[ $hash =~ ^[0-9a-f]{64}$ ]] || die "no SHA-256 for $ff in $manifest"
fetch "$ffbase/$ff" "$hash"

noto=https://raw.githubusercontent.com/notofonts/noto-cjk/f8d157532fbfaeda587e826d4cd5b21a49186f7c
fetch "$noto/Sans/LICENSE" 6a73f9541c2de74158c0e7cf6b0a58ef774f5a780bf191f2d7ec9cc53efe2bf2 Noto-LICENSE
fetch "$noto/Sans/OTF/SimplifiedChinese/NotoSansCJKsc-Regular.otf" 2c76254f6fc379fddfce0a7e84fb5385bb135d3e399294f6eeb6680d0365b74b
fetch "$noto/Serif/OTF/SimplifiedChinese/NotoSerifCJKsc-Regular.otf" 2a2eae2628df83556c54018c41e20fa532c1b862c5256ae8b3f23feb918d12ca

# Explicit Linux wheels allow staging from Git Bash on Windows.
pypi=https://files.pythonhosted.org/packages
fetch "$pypi/b3/dd/2238b898e51bd6d389b7389ffb20d7f4c10066d80351187ec8e303a5a475/numpy-2.2.6-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl" ba10f8411898fc418a521833e014a77d3ca01c15b0c6cdcce6a0d2897e6dbbdf
fetch "$pypi/89/53/e19c21e0c4eb1275c3e2c97b081103b6dfb3938172264d283a519bf728b9/opencv_python_headless-4.12.0.88-cp37-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64.whl" 236c8df54a90f4d02076e6f9c1cc763d794542e886c576a6fee46ec8ff75a7a9
fetch "$pypi/13/92/dcdd147ab02daf405387f0218dcf792dc6dd5b14d2573d40b4caeef01059/pillow-11.3.0-cp311-cp311-manylinux2014_x86_64.manylinux_2_17_x86_64.whl" 91da1d88226663594e3f6b4b8c3c8d85bd504117d043740a8e0ec449087cc494
printf 'Verified cache %s (FFmpeg SHA-256 %s)\n' "$cache" "$hash"
if [[ $mode == --download-only ]]; then exit 0; fi

mkdir -p "$rt/fonts"
cp "$cache"/Noto{SansCJKsc-Regular.otf,SerifCJKsc-Regular.otf,-LICENSE} "$rt/fonts/"
extract() {
    local archive=$1 dest="$rt/$2" tmp
    if [[ -f $dest/.complete ]]; then return; fi
    [[ ! -e $dest ]] || die "unexpected existing directory: $dest"
    tmp=$(mktemp -d "$rt/.extract.XXXXXXXX")
    tar -xJf "$cache/$archive" --strip-components=1 -C "$tmp"
    touch "$tmp/.complete"
    mv -T "$tmp" "$dest"
}
extract "$node.tar.xz" "$node"
extract "$blender.tar.xz" "$blender"
extract "$ff" "ffmpeg-$hash"
"$py" -m venv "$root/.venv"
export PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
"$root/.venv/bin/python" -m pip install --no-index --only-binary=:all: --find-links "$cache" -r "$root/productions/flyby/requirements.txt"
"$root/.venv/bin/python" -m pip check

{
    printf 'export VIRTUAL_ENV=%q\n' "$root/.venv"
    printf 'export PATH=%q:"$PATH"\n' "$root/.venv/bin:$rt/$node/bin:$rt/ffmpeg-$hash/bin:$rt/$blender"
    printf 'export RCR_BLENDER=%q\n' "$rt/$blender/blender"
    printf 'export RCR_FONT_SERIF=%q\n' "$rt/fonts/NotoSerifCJKsc-Regular.otf"
    printf 'export RCR_FONT_SANS=%q\n' "$rt/fonts/NotoSansCJKsc-Regular.otf"
    echo 'export RCR_FONT_INDEX=0 PYTHONNOUSERSITE=1'
    echo 'unset PYTHONHOME PYTHONPATH'
} > "$rt/env.sh.tmp"
source "$rt/env.sh.tmp"
node -v
"$RCR_BLENDER" -b --factory-startup --disable-autoexec -t 1 --python-exit-code 1 --python-expr 'import bpy; print(bpy.app.version_string)'
python - <<'PY'
import sys, os, cv2, numpy, PIL
from PIL import ImageFont
print("Python", sys.version.split()[0], "NumPy", numpy.__version__,
      "OpenCV", cv2.__version__, "Pillow", PIL.__version__)
for key in ("RCR_FONT_SERIF", "RCR_FONT_SANS"):
    print(ImageFont.truetype(os.environ[key], 24, index=int(os.environ["RCR_FONT_INDEX"])).getname())
PY
[[ -x $rt/ffmpeg-$hash/bin/ffmpeg && -x $rt/ffmpeg-$hash/bin/ffprobe ]] || die "unexpected FFmpeg layout"
ffmpeg -version | sed -n '1p'
ffmpeg -v error -nostdin -f lavfi -i color=size=64x64 -frames:v 1 -threads 1 -c:v libx264 -f matroska - |
    ffprobe -v error -show_entries stream=codec_name -of csv=p=0 - | grep -Fx h264
mv -f "$rt/env.sh.tmp" "$rt/env.sh"
printf 'Ready. Run source %q\n' "$rt/env.sh"
