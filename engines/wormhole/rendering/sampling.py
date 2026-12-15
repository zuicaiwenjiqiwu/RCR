import math
import numpy as np

def _grid_offsets(samples):
    for y in range(samples):
        for x in range(samples):
            yield (x + .5) / samples, (y + .5) / samples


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
