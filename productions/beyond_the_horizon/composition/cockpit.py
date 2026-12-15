"""Bake a fixed-eye cabin once; steer a rectilinear camera through its angular transfer atlas."""
import argparse
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "assets/spacecraft/observation_cell.py"
DESIGNS = {"three-port": SOURCE, "panoramic": SOURCE.with_name("panoramic_canopy.py"),
           "spherical": SOURCE.with_name("spherical_canopy.py")}
DEFAULT = Path("output/phase02/cockpit")
PASSES = ("base", "front", "left", "right")


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path):
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.ndim != 3 or raw.shape[-1] != 4 or not np.isfinite(raw).all():
        raise ValueError(f"Invalid RGBA transfer plate: {path}")
    return cv2.cvtColor(raw, cv2.COLOR_BGRA2RGBA)


def prepare_cabin(path=DEFAULT, width=2048, samples=4, threads=4, design="three-port"):
    """Build only when settings/source/checksum differ. Returns the resolved cache path."""
    if design not in DESIGNS:
        raise ValueError(f"Unknown cabin design: {design}")
    source = DESIGNS[design]
    folder = Path(path).resolve()
    if width < 256 or width % 4 or samples < 1 or threads < 1:
        raise ValueError("Specify width >=256 divisible by 4, and positive samples, threads")
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "transfer.json"
    meta = dict(source=_sha(source), width=width, samples=samples,
                device=os.environ.get("RCR_DEVICE", "CPU").upper(), projection="360x90")
    if design != "three-port":
        meta["design"] = design
    if manifest.exists():
        try:
            old = json.loads(manifest.read_text(encoding="utf8"))
            if old["settings"] == meta and all(
                    old["files"][k] == _sha(folder/(k+".exr")) for k in PASSES):
                return folder
        except (ValueError, OSError, KeyError, TypeError):
            pass
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        temp = Path(temp)
        cmd = [os.environ.get("RCR_BLENDER", "blender"), "-b", "--factory-startup",
               "--disable-autoexec", "--python-exit-code", "1", "-t", str(threads),
               "-P", str(source), "--", "--output", str(temp),
               "--width", str(width), "--samples", str(samples)]
        with (folder/"cycles-transfer.log").open("w") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
        hashes = {}
        for key in PASSES:
            file = temp / (key+".exr")
            if _read(file).shape != (width//4,width,4):
                raise ValueError(f"Transfer plate {key}: dimensions differ")
            hashes[key] = _sha(file)
        for key in PASSES:
            (temp/(key+".exr")).replace(folder/(key+".exr"))
        pending = temp/"transfer.json"
        pending.write_text(json.dumps(dict(settings=meta, files=hashes), indent=2), encoding="utf8")
        pending.replace(manifest)
    _load.cache_clear()
    return folder


@lru_cache(maxsize=1)
def _load(folder, stamp):
    # One static sensor plate plus three linear light-response deltas.
    base = _read(folder/"base.exr")
    responses = []
    for name in PASSES[1:]:
        lit = _read(folder/(name+".exr"))
        if lit.shape != base.shape:
            raise ValueError("Mismatched cabin basis")
        # Remove Monte Carlo subtraction noise. The silhouette is sampled once.
        delta = np.maximum(lit[...,:3]-base[...,:3], 0.)
        responses.append(cv2.GaussianBlur(delta, (3,3), .62))
    return base, responses


@lru_cache(maxsize=4)
def _angles(h, w, fov, pitch):
    if not (0 < fov < 175 and abs(pitch) < 45):
        raise ValueError("Invalid cockpit view angles")
    scale = np.float32(2 * math.tan(math.radians(fov)/2) / w)
    x = (np.arange(w,dtype=np.float32) + .5 - w/2) * scale
    z = -(np.arange(h,dtype=np.float32)[:,None] + .5 - h/2) * scale
    c, s = np.float32(math.cos(math.radians(pitch))), np.float32(math.sin(math.radians(pitch)))
    y, z = c-s*z, s+c*z
    lon = np.arctan2(x[None,:], y)
    lat = np.arctan2(z,np.sqrt(x[None,:]**2+y*y))
    if np.max(abs(lat)) >= math.pi/4:
        raise ValueError("Cockpit atlas covers ±45 degrees latitude")
    return lon/(2*np.pi), lat/(np.pi/2)


def _irradiance(panorama, sky):
    # Integrate each lobe from one unturned sky (cosine weighting, equal-solid-angle
    # correction). A directional view alone can only supply a diffuse approximation.
    if panorama is None:
        return [cv2.mean(sky)[:3]]*3
    if panorama.ndim != 3 or panorama.shape[2] != 3 or not np.isfinite(panorama).all():
        raise ValueError("Invalid linear sky panorama")
    low = cv2.resize(np.maximum(panorama,0),(96,48),interpolation=cv2.INTER_AREA)
    lon = np.arange(96) * 360/96 + 180/96 - 180
    lat = np.arange(48) * 180/48 + 90/48 - 90
    values = []
    for yaw in [0,-76,76]:
        weight = (np.cos(np.radians(lat))[:,None]**3 *
                  np.maximum(0,np.cos(np.radians(lon-yaw)))**3)
        values.append((low*weight[...,None]).sum(axis=(0,1))/weight.sum())
    return values


def cabin_layers(folder, state, sky, panorama=None):
    folder = Path(folder).resolve()
    if not (folder/"base.exr").is_file():
        raise FileNotFoundError(f"Run prepare_cabin({str(folder)!r}) before compositing")
    base, responses = _load(folder,(folder/"base.exr").stat().st_mtime_ns)
    h, w = sky.shape[:2]
    lon, lat = _angles(h,w,float(state["hfov_deg"]),float(state.get("pitch_deg",0)))
    u = (.5+lon+float(state["yaw_deg"])/360.)*base.shape[1]-.5
    v = (.5-lat)*base.shape[0]-.5

    def project(image):
        return cv2.remap(image,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)

    plate = project(base)
    lighting = np.zeros_like(sky, dtype=np.float32)
    for response, rgb in zip(responses,_irradiance(panorama,sky)):
        # Compress source dynamic range only for this artistic practical-light approximation.
        gain = np.asarray(rgb,dtype=np.float32)
        lighting += project(response) * (gain/(.11+gain))[None,None,:]
    return plate, lighting


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--design",choices=tuple(DESIGNS),default="three-port")
    parser.add_argument("--width",type=int,default=2048)
    parser.add_argument("--samples",type=int,default=4)
    parser.add_argument("--threads",type=int,default=4)
    print(prepare_cabin(**{("path" if k=="output" else k):v for k,v in vars(parser.parse_args()).items()}))
