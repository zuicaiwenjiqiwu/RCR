"""E43. Seeded celestial emission painted on the finite background sphere."""
from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


@lru_cache(maxsize=1)
def _atlas():
    # Equal-area coordinates: longitude wraps, vertical coordinate is sin(latitude).
    # A single sphere shared by every observer, time, metric, tile and AA subsample.
    rng = np.random.default_rng(674162)
    h, w = 1024, 2048
    z = np.linspace(-1, 1, h, dtype=np.float32)[:, None]
    angle = np.arange(w, dtype=np.float32) * (2*np.pi/w)
    r = np.sqrt(1-z*z)
    x, y = np.cos(angle)*r, np.sin(angle)*r
    noise = np.zeros_like(x)
    for scale, gain in [(3, .72), (7, .40), (16, .21), (35, .13), (80, .08), (196, .042)]:
        lattice = rng.standard_normal((48, 48, 48), dtype=np.float32)
        noise += gain*map_coordinates(lattice, [x*scale, y*scale, np.broadcast_to(z*scale, x.shape)],
                                       order=1, mode="grid-wrap")
    belt = z + .34*x - .09*y + .09*noise
    clouds = np.exp(-6.*belt**2) * np.exp(.88*noise - .32)
    clouds *= (.26 + .74*(1 - np.exp(-150*(belt + .045*noise)**2)))
    stars = np.zeros_like(x)
    j, i = rng.integers(0, h, 15400), rng.integers(0, w, 15400)
    np.add.at(stars, (j, i), .009*rng.uniform(.04, 1., len(i))**(-1.55))
    glow = gaussian_filter(stars, 2.3, mode=("reflect", "wrap"))
    stars = gaussian_filter(stars, .87, mode=("reflect", "wrap")) + .19*glow
    stars *= np.minimum(1., 6.*r)
    atlas = np.empty((3, h, w), dtype=np.float32)
    for k, (floor, tint, st) in enumerate(zip(
            [.00014, .00022, .00048], [.00051, .00152, .00330], [.67, .82, 1.])):
        atlas[k] = floor + tint*clouds + st*stars
    atlas.setflags(write=False)
    return atlas


def background(values, status):
    """Linear RGB from actual sphere intersections only, before exposure or AA."""
    status = np.asarray(status)
    xyz = np.asarray(values)[..., 13:16]
    if xyz.shape != status.shape + (3,):
        raise ValueError("Need matching status and traced xyz channels 13:16")
    out = np.zeros(xyz.shape, dtype=np.float32)
    valid = status == 1
    if not valid.any():
        return out
    pos = xyz[valid]
    radius = np.linalg.norm(pos, axis=-1)
    if not (np.isfinite(radius) & (radius > 0)).all():
        raise ValueError("Nonfinite or null background endpoint")
    atlas = _atlas()
    _, h, w = atlas.shape
    u = np.arctan2(pos[:, 1], pos[:, 0]) * (w/(2*np.pi))
    v = np.clip((pos[:, 2]/radius + 1)*((h-1)/2), 0, h-1)
    out[valid] = np.stack([map_coordinates(channel, [v, u], order=1, mode="grid-wrap")
                           for channel in atlas], axis=-1)
    return out
