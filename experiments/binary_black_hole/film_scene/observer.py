"""A prescribed, timelike observer, not a claimed free-fall orbit."""
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

SECONDS = np.array([0., 15., 23., 28., 30., 34., 40.])
TIMES = np.array([450., 800., 875., 895., 898., 910., 940.])
_clock = PchipInterpolator(SECONDS, TIMES, extrapolate=False)
# x, y, z and horizontal screen half-width in the observer rest frame.
_path = CubicSpline(TIMES, [
    [-1.60, 11.7, 3.40, 1.02], [-.10, 11., 2.75, .96],
    [.26, 10.8, 2.52, .93], [.36, 10.72, 2.5, .90],
    [.39, 10.71, 2.50, .895], [.55, 10.72, 2.54, .88],
    [1.10, 11.20, 3.00, .91]], bc_type="natural", extrapolate=False)


def time_at(seconds):
    """Film seconds -> ADM coordinate time in M, inclusive end for interpolation."""
    t = _clock(seconds)
    if not np.isfinite(t).all():
        raise ValueError("Film clock is limited to 0–40 seconds")
    return float(t) if t.ndim == 0 else t


def frame_at(model, t):
    """Return position, 4x4 frame rows (u, right, up, forward), half-width."""
    if not TIMES[0] <= t <= TIMES[-1]:
        raise ValueError("Outside observer track")
    pose = _path(t)
    pos = pose[:3]
    g = model.metric(t, pos)
    v = np.r_[1., _path(t, 1)[:3]]
    norm = -v @ g @ v
    if not norm > 0:
        raise ValueError("Non-timelike camera")
    u = v / np.sqrt(norm)

    def unit_spatial(x, *axes):
        a = np.r_[0., x]
        a += (a @ g @ u) * u
        for axis in axes:
            a -= (a @ g @ axis) * axis
        length2 = a @ g @ a
        if not length2 > 1e-12:
            raise ValueError("Degenerate observer screen")
        return a / np.sqrt(length2)

    front = unit_spatial(-pos)
    right = unit_spatial(np.cross(-pos, [0., 0., 1.]), front)
    up = unit_spatial([0., 0., 1.], front, right)
    return pos, np.stack((u, right, up, front)), float(pose[3])


def camera(model, t, width, dx=0., dy=0., row=None, col=None):
    """Packed 7D state for disk_transfer.render. Optional sparse indices, +dy down."""
    if width < 16 or width % 16 or int(width) != width:
        raise ValueError("Use a positive width divisible by 16")
    height = width * 9 // 16
    if row is None and col is None:
        row, col = np.ogrid[:height, :width]
    elif row is None or col is None:
        raise ValueError("Provide both row and column indices")
    y, x, dx, dy = np.broadcast_arrays(row, col, dx, dy)
    if not ((0 <= y) & (y < height) & (0 <= x) & (x < width)
            & (abs(dx) <= .5) & (abs(dy) <= .5)).all():
        raise ValueError("Off-screen sample")
    pos, basis, extent = frame_at(model, t)
    g = model.metric(t, pos)
    a = (x + .5 + dx - width/2) * (2*extent/width)
    b = (height/2 - y - .5 - dy) * (2*extent/width)
    u, right, up, front = basis @ g[:, 1:]
    p = u - (front + a[..., None]*right + b[..., None]*up) / np.sqrt(1+a*a+b*b)[..., None]
    norm = np.linalg.norm(p, axis=-1, keepdims=True)
    return np.ascontiguousarray(np.concatenate(
        (np.broadcast_to(pos, p.shape), p/norm, np.log(norm)), axis=-1))
