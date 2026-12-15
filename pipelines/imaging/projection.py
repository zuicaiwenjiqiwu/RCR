"""Pixel centres; local axes +X right, +Y up, +Z forward. Angles in degrees."""
import os
from pathlib import Path
import numpy as np


def tiles(width, height, rows=64):
    """Generate independent whole-row tiles. Use global pixel coordinates."""
    if min(width, height, rows) < 1:
        raise ValueError("nonpositive dimensions")
    for y in range(0, height, rows):
        yield slice(y, min(height, y + rows))


def _grid(w, h, rows):
    if min(w, h) < 1:
        raise ValueError("nonpositive dimensions")
    x = 2.0 * ((np.arange(w) + .5) / w) - 1
    y = 1 - 2.0 * ((np.arange(h)[rows] + .5) / h)
    return np.meshgrid(x, y)


def perspective(width, height, hfov_deg, yaw_deg=0., pitch_deg=0., *, rows=slice(None)):
    if not 0 < hfov_deg < 180 or not np.isfinite([yaw_deg, pitch_deg]).all():
        raise ValueError("invalid lens")
    x, y = _grid(width, height, rows)
    scale = np.tan(np.radians(hfov_deg) / 2)
    x *= scale
    y *= scale * height / width
    a, b = np.radians([yaw_deg, pitch_deg])
    z = np.cos(b) - y*np.sin(b)
    dirs = np.stack((x*np.cos(a)+z*np.sin(a), y*np.cos(b)+np.sin(b),
                     z*np.cos(a)-x*np.sin(a)), axis=-1)
    return dirs / np.linalg.norm(dirs, axis=-1, keepdims=True)


def equirectangular(width, height, *, rows=slice(None)):
    x, y = _grid(width, height, rows)
    lon, lat = np.pi*x, (np.pi/2)*y
    return np.stack((np.sin(lon)*np.cos(lat), np.sin(lat),
                     np.cos(lon)*np.cos(lat)), axis=-1)


def cubemap(size):
    """Six square direction fields; poles have +Z at bottom of +Y/top of -Y."""
    return {name: perspective(size, size, 90, yaw, pitch)
            for name, yaw, pitch in (("pz",0,0), ("px",90,0), ("nz",180,0),
                                     ("nx",-90,0), ("py",0,90), ("ny",0,-90))}


def sample_pano(rgb, directions):
    """Bilinear sampling; wrap longitude, clamp latitude; never smear opposite poles."""
    im = np.asarray(rgb)
    d = np.asarray(directions)
    if im.ndim != 3 or im.shape[-1] != 3 or d.shape[-1] != 3:
        raise ValueError("RGB image and xyz vectors required")
    h, w = im.shape[:2]
    norm = np.linalg.norm(d, axis=-1)
    if np.any(norm <= 0) or not np.isfinite(norm).all():
        raise ValueError("undefined direction")
    x = (np.arctan2(d[..., 0], d[..., 2])/(2*np.pi)+.5)*w-.5
    y = np.clip((.5-np.arcsin(np.clip(d[...,1]/norm, -1, 1))/np.pi)*h-.5, 0, h-1)
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x-i)[..., None], (y-j)[..., None]
    def line(row):
        return im[row, i % w]*(1-fx) + im[row, (i+1)%w]*fx
    return line(j)*(1-fy) + line(np.minimum(j+1, h-1))*fy


def _cv():
    os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    import cv2
    return cv2


def write_exr(path, rgb):
    """Full-float linear RGB. No clipping, transfer curve, grading or gamma."""
    p = Path(path)
    im = np.asarray(rgb, dtype=np.float32)
    if p.suffix.lower() != ".exr" or im.ndim != 3 or im.shape[-1] != 3 or not np.isfinite(im).all():
        raise ValueError("finite linear H×W×3 and .exr required")
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.stem + f".{os.getpid()}.tmp.exr")
    if not _cv().imwrite(str(tmp), im[..., ::-1]):
        raise IOError(f"EXR encode failed: {p}")
    tmp.replace(p)


def read_exr(path):
    cv = _cv()
    im = cv.imread(str(path), cv.IMREAD_UNCHANGED)
    if im is None or im.ndim != 3 or im.shape[-1] != 3 or im.dtype.kind != "f":
        raise ValueError("expected float RGB EXR")
    return im[..., ::-1].copy()
