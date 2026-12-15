"""One-way, feature-tagged nested grid for E34; never used to label rays."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import map_coordinates, distance_transform_edt
from scipy.interpolate import CubicSpline

from engines.binary_black_hole.physics.candidates import Candidate
from engines.binary_black_hole.physics.orbit import Orbit
from ..horizons.run import SAMPLE
from ..round4_horizon.solver import coefficients, diagnostics, evolve, rhs


def coords(axes):
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)


def prolong(axis, field, x):
    """Cubic spline prolongation, no extrapolation across outer domain."""
    u = (x-axis[0])/(axis[1]-axis[0])
    if u.min() < -1e-9 or u.max() > len(axis)-1+1e-9:
        raise ValueError("patch outside parent")
    return map_coordinates(field, np.moveaxis(u, -1, 0), order=3, mode="nearest")


def tag(axis, field, orbit, t):
    # Weakest link = least negative axis sample between the two coordinate centres.
    a, b = (v[2] for v in orbit.bodies(t))
    line = np.linspace(a, b, 101)[15:86]
    cut = prolong(axis, field, line)
    center = line[np.argmax(cut)]
    dx = axis[1]-axis[0]
    center = dx*np.rint(center/dx)
    return center, float(cut.max())


def active_band(f, width):
    """Both sides of the zero set, measured in grid cells, not field units."""
    if width < 4:
        raise ValueError("need a three-cell stencil plus active layer")
    sign = f < 0
    if not sign.any() or sign.all():
        raise ValueError("no cut edge in patch")
    return (distance_transform_edt(sign)+distance_transform_edt(~sign)) <= width


def nested(metric, axis, start, stop, center, times, parent, ratio, half, cfl=.68, band=None):
    """Refine the tagged neck by a factor of ratio, supplying three halo layers."""
    dx = (axis[1]-axis[0])/ratio
    p = int(half*ratio)
    u = (np.arange(-p-3,p+3)+.5)*dx
    x = coords([u+v for v in center])
    inside = (slice(3, -3),)*3
    ghost = np.ones(x.shape[:-1], bool)
    ghost[inside] = False
    sample = np.array([prolong(axis, f, x[ghost]) for f in parent])
    boundary = CubicSpline(-times, sample)
    f = prolong(axis, parent[0], x)
    t = start
    if times[-1]!=stop or times[0]!=start or not np.all(np.diff(times)<0):
        raise ValueError("invalid parent sequence")
    current = coefficients(metric(t, x))
    peak = 0.
    steps = 0
    active_total = 0
    for target in times[1:]:
        while t > target + 1e-12:
            h = min(cfl*dx/current[-1], t-target)
            while True:
                end = coefficients(metric(t-h, x))
                mid = coefficients(metric(t-h/2, x))
                local = h*max(current[-1], end[-1], mid[-1])/dx
                if local <= cfl*(1+1e-12):
                    break
                h *= .98*cfl/local
            peak = max(peak, local)
            active = active_band(f,band) if band else np.ones_like(f,bool)
            active_total += int(active[inside].sum())
            y = f+h*rhs(f, dx, current)*active
            y[ghost] = boundary(h-t)
            z = .75*f+.25*(y+h*rhs(y, dx, end)*active)
            z[ghost] = boundary(h/2-t)
            f = (f+2*(z+h*rhs(z, dx, mid)*active))/3
            f[ghost] = boundary(h-t)
            current, t, steps = end, t-h, steps+1
        if not np.isfinite(f).all():
            raise ValueError("nonfinite patch")
        row = dict(dx=dx, steps=steps, peak_cfl=peak, t=float(target))
        if band:
            row["updated_fraction"] = active_total / (steps*f[inside].size)
        yield f[inside], row


def summary(f):
    d = diagnostics(f)
    return [len(d["interior_sizes"]), d["components26"], d["closed_candidate"]]


def run(n, start=887., stop=883., interval=.25, controls=False, band=None):
    o = Orbit(SAMPLE)
    m = Candidate(o, "adm").metric
    times = np.linspace(start, stop, round((start-stop)/interval)+1)
    snapshots = list(evolve(m, o, times, n))
    axis = snapshots[0][1]
    parent = [s[2] for s in snapshots]
    center, link = tag(axis, parent[0], o, start)
    result = dict(n=n, sample_sha256=sha256(SAMPLE.read_bytes()).hexdigest(),
                  parent_dx=axis[1]-axis[0], times=times.tolist(), center=center.tolist(),
                  tag_value=link, parent=[summary(f) for f in parent], cases=[])
    cases = [(2, 4), (3, 4)] + ([(2, 5)] if controls else [])
    if band:
        cases = [(2,5)]
        result["band_cells"] = band
    for ratio, half in cases:
        # Keep the fine lattice aligned with the tagged block, avoiding z=0.
        dx = (axis[1]-axis[0])/ratio
        lattice = (np.arange(-((n-1)*ratio//2), (n-1)*ratio//2)+.5)*dx
        x = coords([lattice]*3)
        idx = np.rint(center/dx).astype(int)+len(lattice)//2
        block = tuple(slice(k-half*ratio, k+half*ratio) for k in idx)
        case = dict(ratio=ratio, half=half, rows=[])
        for i, (patch, row) in enumerate(nested(m, axis, start, stop, center, times,
                                                parent, ratio, half, band=band), 1):
            composite = prolong(axis, parent[i], x)
            original = composite[block].copy()
            row["interpolated"] = summary(composite)
            composite[block] = patch
            row["composite"] = summary(composite)
            row["changed_signs"] = int(np.count_nonzero((patch<0) != (original<0)))
            d = abs(patch-original)
            row["seam_max"] = float(max(np.take(d, [0,-1], axis=k).max() for k in range(3)))
            row["axis_peak"] = tag(axis, parent[i], o, row["t"])[1]
            a,b = (v[2] for v in o.bodies(row["t"]))
            row["refined_axis_peak"] = float(prolong(lattice, composite, np.linspace(a,b,101)[15:86]).max())
            case["rows"].append(row)
        result["cases"].append(case)
        print(n, ratio, half, [(r["t"],r["composite"]) for r in case["rows"]],flush=True)
    return result


if __name__=="__main__":
    n = int(sys.argv[1])
    data = run(n,controls=n==20,band=int(sys.argv[3]) if len(sys.argv)>3 else None)
    out = Path(sys.argv[2])
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("x",encoding="utf-8") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write("\n")
