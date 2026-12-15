from collections import Counter
import math
import numpy as np
from ..physics import trace
from .sampling import footprint_flags, _grid_offsets

def _counts(a):
    v, n = np.unique(a, return_counts=True)
    return Counter({int(k): int(i) for k, i in zip(v, n)})


def environment(sky, args, view, universe, *, nebula):
    y, x = np.mgrid[:args.height, :args.width]
    total = np.zeros(x.shape + (3,), dtype=np.float64)
    side = np.full(x.shape, universe, dtype=np.int8)
    for u, v in _grid_offsets(args.samples):
        d = view.rays(x + u, y + v, args.width, args.height)
        total += sky.sample(d, side, stars=not nebula, nebula=nebula,
                            star_sigma=args.star_sigma)
    return total / args.samples**2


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
