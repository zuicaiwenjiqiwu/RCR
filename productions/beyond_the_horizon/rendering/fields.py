"""Checkpointed ray fields; geometry, source radiance and grades stay separate."""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image

from engines.kerr_infall.backends import (equirectangular, perspective, read_exr,
                               trace_rays, write_exr)
from ..timeline import anchors, frame_state
from engines.kerr_infall.rendering import RayGrid


from rcr.io import digest, save, fingerprint


def save_png(path, pixels):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.png")
    Image.fromarray(pixels).save(tmp, compress_level=2)
    tmp.replace(path)


def valid(marker, key, files):
    try:
        m = json.loads(marker.read_text(encoding="utf8"))
        return m["key"] == key and m["sha256"] == [digest(f) for f in files]
    except (OSError, KeyError, ValueError, TypeError):
        return False


# Status 0..5: background, source, boundary, no source, step limit, numerical failure.
PALETTE = np.array([[66, 170, 210], [255, 226, 95], [40, 50, 72], [10, 12, 17],
                    [255, 115, 0], [255, 0, 222]], dtype=np.uint8)


class Fields(RayGrid):
    def __init__(self, out, cfg, profile, worldline, backend, precision, key, jobs=1):
        self.out, self.cfg, self.p = out, cfg, cfg["profiles"][profile]
        self.fps, self.count = self.p["fps"], cfg["duration_s"] * self.p["fps"]
        self.w, self.key = worldline, key
        super().__init__(backend, precision, jobs, cfg["rays"] | cfg["accuracy"].get(profile, {}))
        self.timer = {}

    @lru_cache(maxsize=48)
    def state(self, frame):
        return frame_state(self.w, self.cfg, self.fps, frame)

    def begin(self, i):
        self.timer = dict(frame=i, total_s=0., ray_s=0., panorama_s=0., blender_s=None,
                          composite_s=0., failed_rays=0, rays=0, retries=0,
                          reused_physics=True)

    def plate_paths(self, kind, frame):
        name = f"{frame:04}"
        return (self.out / kind / (name + ".exr"),
                self.out / "diagnostics" / kind / (name + ".png"),
                self.out / "diagnostics" / kind / (name + ".json"))

    def plate(self, kind, frame, reuse_only):
        start = time.perf_counter()
        path, status_path, meta = self.plate_paths(kind, frame)
        key = f"{self.key}/{kind}/{frame}"
        if valid(meta, key, [path, status_path]):
            return read_exr(path)
        if reuse_only:
            raise ValueError(f"Missing or stale physics plate: {path}")
        s = self.state(frame)
        if kind == "panorama":
            w = self.p["pano_width"]
            dirs = equirectangular(w, w//2)
        else:
            scale = self.p.get("direction_scale", 1)
            dirs = perspective(self.p["width"]//scale, self.p["height"]//scale, s["hfov_deg"],
                               s["yaw_deg"], s["pitch_deg"])
        result = self.trace(s, dirs)
        rgb, status = np.asarray(result["rgb"], np.float32), result["status"]
        if (rgb.shape != dirs.shape or status.shape != dirs.shape[:-1]
                or not np.isfinite(rgb).all() or np.any((status < 0) | (status > 5))):
            raise ArithmeticError(f"Invalid ray grid at {frame}")
        counts = np.bincount(status.ravel(), minlength=6).tolist()
        # Numerical failures are explicit, never flattened to physical darkness.
        rgb[status >= 4] = [1., 0., 1.]
        write_exr(path, rgb)
        save_png(status_path, PALETTE[status])
        dt = time.perf_counter() - start
        checks = {k: float(np.max(result[k][status == 0], initial=0.))
                  for k in ("null_defect", "lz_error") if k in result}
        save(meta, dict(key=key, frame=frame, counts=counts, seconds=dt,
                        source_hit_error_max=checks or None,
                        opencl=result.get("opencl"), sha256=[digest(path), digest(status_path)]))
        self.timer["panorama_s" if kind == "panorama" else "ray_s"] += dt
        self.timer["rays"] += int(status.size)
        self.timer["failed_rays"] += sum(counts[4:])
        self.timer["reused_physics"] = False
        return rgb

    def sample(self, frame, reuse_only=False):
        """Return state, equirectangular light field, perspective view and hashes."""
        s = self.state(frame).copy()
        first, last, alpha = anchors(frame, self.count, self.p["anchor_stride"])
        pano = self.plate("panorama", first, reuse_only)
        files = [self.plate_paths("panorama", first)[0]]
        if first != last:
            pano = (1-alpha)*pano + alpha*self.plate("panorama", last, reuse_only)
            files.append(self.plate_paths("panorama", last)[0])
        sky = self.plate("perspective", frame, reuse_only)
        files.append(self.plate_paths("perspective", frame)[0])
        if self.p.get("direction_scale", 1) != 1:
            sky = cv2.resize(sky, (self.p["width"], self.p["height"]),
                             interpolation=cv2.INTER_LINEAR)
        state_path = self.out / "states" / f"{frame:04}.json"
        stamp = self.out / "states" / f"{frame:04}.sha.json"
        if valid(stamp, self.key, [state_path]):
            s = json.loads(state_path.read_text(encoding="utf8"))
        else:
            if reuse_only:
                raise ValueError(f"Missing or stale state: {state_path}")
            t = time.perf_counter()
            # A real ray pointing aft in the transported *cabin*, not at screen centre.
            ray = self.trace(s, np.array([[0.,0.,-1.]]))
            status = int(ray["status"][0])
            s.update(frequency_shift=float(ray["shift"][0]) if status == 0 else None,
                     reference_status=status, reference_direction=[0.,0.,-1.],
                     panorama_anchors=[first, last], interpolation_alpha=alpha)
            save(state_path, s)
            save(stamp, dict(key=self.key, sha256=[digest(state_path)]))
            self.timer["ray_s"] += time.perf_counter() - t
            self.timer["failed_rays"] += int(status >= 4)
            self.timer["rays"] += 1
            self.timer["reused_physics"] = False
        return s, pano, sky, [state_path, *files]
