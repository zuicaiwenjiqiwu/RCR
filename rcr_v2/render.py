"""Deterministic low-resolution stills for the RCR V2 wormhole pipeline."""

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image

from .optics import present
from .physics import trace
from .sky import Sky


@dataclass(frozen=True)
class View:
    forward: tuple
    hfov: float

    def rays(self, x, y, w, h):
        forward = np.asarray(self.forward, dtype=float)
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0., 0., 1.])
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        sx = (2 * x / w - 1) * math.tan(math.radians(self.hfov) / 2)
        sy = (1 - 2 * y / h) * math.tan(math.radians(self.hfov) / 2) * h / w
        d = forward + sx[..., None] * right + sy[..., None] * up
        return d / np.linalg.norm(d, axis=-1, keepdims=True)


def _counts(a):
    v, n = np.unique(a, return_counts=True)
    return Counter({int(k): int(i) for k, i in zip(v, n)})


def _grid_offsets(samples):
    for y in range(samples):
        for x in range(samples):
            yield (x + .5) / samples, (y + .5) / samples


def environment(sky, args, view, universe, *, nebula):
    y, x = np.mgrid[:args.height, :args.width]
    total = np.zeros(x.shape + (3,), dtype=np.float64)
    side = np.full(x.shape, universe, dtype=np.int8)
    for u, v in _grid_offsets(args.samples):
        d = view.rays(x + u, y + v, args.width, args.height)
        total += sky.sample(d, side, stars=not nebula, nebula=nebula,
                            star_sigma=args.star_sigma)
    return total / args.samples**2


def footprint_flags(direction, universe, threshold_rad):
    """Conservative screen-neighbor trigger for angular warp or branch changes.

    No angular interpolation, especially across opposite asymptotic skies.
    This is an adaptive supersampler, not a full Jacobi beam solver.
    """
    if not np.isfinite(threshold_rad) or threshold_rad <= 0:
        raise ValueError("angular threshold must be positive and finite")
    hit = np.zeros(universe.shape, dtype=bool)
    limit = math.cos(threshold_rad)
    for axis in (0, 1):
        lo = (slice(None, -1), slice(None)) if axis == 0 else (slice(None), slice(None, -1))
        hi = (slice(1, None), slice(None)) if axis == 0 else (slice(None), slice(1, None))
        pair_ok = (universe[lo] != 0) & (universe[hi] != 0)
        angular = np.sum(direction[lo] * direction[hi], axis=-1) < limit
        mark = (universe[lo] != universe[hi]) | (pair_ok & angular)
        hit[lo] |= mark
        hit[hi] |= mark
    return hit | (universe == 0)


def wormhole(sky, args, view):
    h, w = args.height, args.width
    y, x = np.mgrid[:h, :w]
    physics = {"l": args.l, "spin": args.spin, "beta": args.beta, "model": args.metric,
               "half_length": args.dneg_half_length, "width": args.dneg_width}
    ray_status, universes = Counter(), Counter()
    max_null, max_angular, scalar_fallbacks = 0., None, 0
    g_min, g_max = math.inf, -math.inf

    def trace_at(px, py):
        return trace(view.rays(px, py, w, h), **physics)

    def accumulate(px, py, n):
        nonlocal max_null, max_angular, scalar_fallbacks, g_min, g_max
        rgb = np.zeros(px.shape + (3,))
        cube = np.zeros(px.shape + (3,), dtype=np.int16)
        for u, v in _grid_offsets(n):
            result = trace_at(px + u, py + v)
            good = (result.status == 0) & (np.abs(result.universe) == 1)
            ray_status.update(_counts(result.status))
            universes.update(_counts(result.universe))
            cube[..., 0] += result.universe == -1
            cube[..., 1] += result.universe == 1
            cube[..., 2] += ~good
            if np.any(good):
                g = result.g[good]
                if not np.all(np.isfinite(g) & (g > 0)):
                    raise RuntimeError("invalid redshift on a successful ray")
                g_min, g_max = min(g_min, float(np.min(g))), max(g_max, float(np.max(g)))
                err = result.null_error[good]
                if not np.all(np.isfinite(err)):
                    raise RuntimeError("invalid constraint diagnostic on a successful ray")
                max_null = max(max_null, float(np.max(np.abs(err))))
                angular = result.angular_error[good]
                scalar_fallbacks += int(np.isnan(angular).sum())
                finite = angular[np.isfinite(angular)]
                if finite.size:
                    bound = float(finite.max())
                    max_angular = bound if max_angular is None else max(max_angular, bound)
                radiance = sky.sample(result.direction[good], result.universe[good],
                                      stars=True, nebula=not args.no_nebula,
                                      star_sigma=args.star_sigma)
                if args.radiance == "bolometric":
                    # Explicit gray sensitivity preview, not calibrated spectral RGB.
                    radiance = radiance * g[:, None]**4
                rgb[good] += radiance
        # Unresolved samples keep their pixel-area weight (black) and remain explicitly tallied.
        return rgb / n**2, cube / n**2

    center = trace_at(x+.5, y+.5)
    refine_mask = np.zeros_like(x, dtype=bool)
    if args.refine > args.samples:
        refine_mask = footprint_flags(center.direction, center.universe, math.radians(args.warp_deg))
    base_mask = ~refine_mask
    linear = np.zeros((h, w, 3))
    coverage = np.zeros((h, w, 3))
    for mask, count in ((base_mask, args.samples), (refine_mask, args.refine)):
        if np.any(mask):
            linear[mask], coverage[mask] = accumulate(x[mask], y[mask], count)
    stats = {
        "ray_status": dict(sorted(ray_status.items())),
        "universes": dict(sorted(universes.items())),
        "coverage_fraction": {"-1": float(coverage[..., 0].mean()),
                              "1": float(coverage[..., 1].mean()),
                              "unresolved": float(coverage[..., 2].mean())},
        "max_null_error": max_null if g_min < math.inf else None,
        "null_error_scope": "initial constraint for quadrature; orbit drift for scalar fallback",
        "max_quadrature_angle_change_rad": max_angular,
        "successful_scalar_fallbacks": scalar_fallbacks,
        "g_range": [g_min, g_max] if g_min < math.inf else None,
        "center_probes": int(x.size),
        "refined_pixels": int(refine_mask.sum()),
        "sample_rays": int(sum(ray_status.values())),
    }
    return linear, stats, {"coverage": coverage.astype(np.float32),
                           "direction": center.direction.astype(np.float32),
                           "universe": center.universe, "g": center.g.astype(np.float32),
                           "status": center.status, "refined": refine_mask}


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def emit(out, name, linear, args, stamp, diagnostics):
    if not (np.all(np.isfinite(linear)) and np.min(linear) >= 0):
        raise RuntimeError(f"{name}: invalid linear radiance")
    png = out / f"{name}.png"
    tmp = out / f"{name}.png.tmp"
    rgb = present(linear, exposure=args.exposure, psf=not args.no_psf,
                  glare=args.glare, scientific=args.scientific)
    Image.fromarray(rgb).save(tmp, format="PNG")
    os.replace(tmp, png)
    if args.diagnostics:
        np.savez_compressed(out / f"{name}.npz", linear_hdr=linear.astype(np.float32), **diagnostics)
    stamp.update({"sha256": _sha(png), "hdr_peak": float(np.max(linear)),
                  "hdr_mean": float(np.mean(linear)), "bytes": png.stat().st_size})
    print(f"{name}: {png}", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", choices=("all", "stars", "nebula", "wormhole"), default="all")
    p.add_argument("--output", type=Path, default=Path("output/v2-stills"))
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--height", type=int, default=288)
    p.add_argument("--samples", type=int, choices=range(1, 9), default=2,
                   help="regular samples per pixel axis")
    p.add_argument("--refine", type=int, choices=range(1, 13), default=4,
                   help="samples per axis for high-warp/mixed-branch pixels, <= samples disables it")
    p.add_argument("--warp-deg", type=float, default=3.)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--catalog", type=Path, help="optional small Gaia-compatible CSV for universe +1")
    p.add_argument("--magnitude-limit", type=float, default=7.0)
    p.add_argument("--star-sigma", type=float, default=.0013, help="angular source reconstruction scale [rad]")
    p.add_argument("--l", type=float, default=1.85)
    p.add_argument("--spin", type=float, default=.12)
    p.add_argument("--beta", type=float, default=-.10, help="radial camera speed, positive outward")
    p.add_argument("--metric", choices=("teo", "ellis", "dneg"), default="teo")
    p.add_argument("--dneg-half-length", type=float, default=.5)
    p.add_argument("--dneg-width", type=float, default=.05)
    p.add_argument("--hfov", type=float, default=104., help="wormhole horizontal field of view, degrees")
    p.add_argument("--sky-fov", type=float, default=84., help="direct-sky horizontal field of view, degrees")
    p.add_argument("--yaw", type=float, default=0., help="wormhole view yaw offset from throat, degrees")
    p.add_argument("--pitch", type=float, default=1.5, help="wormhole view pitch offset, degrees")
    p.add_argument("--side", type=int, choices=(-1, 1), default=1, help="direct environment asset to show")
    p.add_argument("--radiance", choices=("rgb", "bolometric"), default="rgb",
                   help="default RGB asset radiance or optional gray g^4 sensitivity")
    p.add_argument("--exposure", type=float, default=0., help="EV, fixed within a batch")
    p.add_argument("--scientific", action="store_true", help="bypass lens PSF and glare")
    p.add_argument("--no-psf", action="store_true")
    p.add_argument("--no-nebula", action="store_true", help="remove nebula from wormhole view")
    p.add_argument("--glare", action="store_true", help="optionally include the optical scattering wing")
    p.add_argument("--diagnostics", action="store_true", help="save float HDR and ray diagnostics as NPZ")
    args = p.parse_args(argv)
    if not (16 <= args.width <= 1920 and 16 <= args.height <= 1080 and
            10 <= args.hfov <= 150 and 10 <= args.sky_fov <= 150 and abs(args.pitch) <= 80 and
            np.all(np.isfinite([args.l, args.spin, args.beta, args.yaw, args.warp_deg, args.exposure, args.magnitude_limit,
                                args.star_sigma, args.dneg_half_length, args.dneg_width])) and
            args.star_sigma > 0 and args.dneg_half_length >= 0 and args.dneg_width > 0 and
            abs(args.beta) < 1 and args.warp_deg > 0 and 0 <= args.seed < 2**32):
        p.error("invalid image size, field of view, exposure, seed or camera settings")
    args.output.mkdir(parents=True, exist_ok=True)
    output = args.output
    config = vars(args).copy()
    del config["output"]
    del config["catalog"]
    config["catalog"] = ({"name": args.catalog.name, "sha256": _sha(args.catalog)}
                         if args.catalog else {"kind": "synthetic"})
    report = {"schema": 1, "width": args.width, "height": args.height,
              "samples_per_axis": args.samples, "config": config, "scenes": {}}
    sky = Sky(seed=args.seed, catalog=args.catalog, magnitude_limit=args.magnitude_limit)
    center = View((1, 0, 0), args.sky_fov)
    for name in ("stars", "nebula", "wormhole"):
        if args.scene not in ("all", name):
            continue
        t0 = time.monotonic()
        if name == "wormhole":
            yaw, pitch = map(math.radians, (args.yaw, args.pitch))
            front = (-math.cos(yaw)*math.cos(pitch), math.sin(yaw)*math.cos(pitch), math.sin(pitch))
            linear, stats, dbg = wormhole(sky, args, View(front, args.hfov))
        else:
            linear = environment(sky, args, center, args.side, nebula=(name == "nebula"))
            stats, dbg = {"universe": args.side}, {}
        emit(output, name, linear, args, stats, dbg)
        stats["elapsed_s"] = round(time.monotonic() - t0, 3)
        report["scenes"][name] = stats
    tmp = output / "report.json.tmp"
    tmp.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf8")
    os.replace(tmp, output / "report.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
