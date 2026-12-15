"""Instantaneously boosted, aligned-spin superposed Kerr-Schild ansatz."""
import numpy as np

from .orbit import blend

FLAT = np.diag([-1., 1., 1., 1.])


def kerr_term(point, mass, a, center, velocity):
    v2 = velocity @ velocity
    # During the interpolation the two terms each tend to half the
    # remnant mass but carry its full Kerr length. Only the sum is a BH.
    if not 0 <= v2 < 1 or not np.isfinite(a) or mass <= 0:
        raise ValueError("Invalid Kerr parameters or boost")
    gamma = 1 / np.sqrt(1-v2)
    c = gamma**2 / (gamma+1)
    delta = np.asarray(point, dtype=float) - center
    # Instantaneous rest position, evaluated at the global event.
    xyz = delta + c * (delta @ velocity)[..., None] * velocity
    x, y, z = np.moveaxis(xyz, -1, 0)
    b = x*x + y*y + z*z - a*a
    r2 = .5 * (b + np.hypot(b, 2*a*z))
    if np.any(r2 <= 0):
        raise ValueError("Kerr coordinate disk")
    r = np.sqrt(r2)
    l = np.stack([(r*x+a*y)/(r2+a*a), (r*y-a*x)/(r2+a*a), z/r], axis=-1)
    dot = l @ velocity
    cov = np.concatenate([(gamma*(1-dot))[..., None],
                          l + (c*dot-gamma)[..., None]*velocity], axis=-1)
    h = mass*r**3 / (r2*r2 + a*a*z*z)
    return (2*h)[..., None, None] * cov[..., :, None] * cov[..., None, :]


def _superposition(orbit, t, point):
    bodies = orbit.bodies(t)
    w = blend((t-orbit.common+8)/11)
    af = orbit.mf*orbit.chi
    if not bodies:
        zero = np.zeros(3)
        return FLAT + kerr_term(point, orbit.mf, af, zero, zero)
    g = FLAT.copy()
    # Combi & Ressler II.4, with an explicit center taper to zero recoil.
    for m, a, center, v in bodies:
        g = g + kerr_term(point, (1-w)*m + w*orbit.mf/2, (1-w)*a + w*af,
                          (1-w)*center, (1-w)*v)
    return g


def metric(orbit, t, point):
    g = _superposition(orbit, t, point)
    # Spatial block is I plus positive semidefinite terms. Negative determinant
    # therefore selects one timelike direction even inside an ergoregion.
    if not np.all(np.isfinite(g)) or np.any(np.linalg.det(g) >= 0):
        raise ValueError("Unresolved non-Lorentzian or nonfinite metric")
    return g


def signature_scan(orbit):
    # Off-equator planes avoid the coordinate disks. This is a diagnostic,
    # not a horizon finder or a classification of camera rays.
    axis = np.arange(-6., 6., .125) + .0625
    planes = [.125, .5, 1., 2.]
    points = np.stack(np.meshgrid(planes, axis, axis, indexing="ij"), axis=-1)
    points = points[..., [1, 2, 0]]
    result = []
    for t in (0., 450., 800., 875., 890., 893., 895., 898., 900., 903.):
        det = np.linalg.det(_superposition(orbit, t, points))
        if not np.isfinite(det).all():
            raise ValueError("Nonfinite determinant")
        result.append(dict(t=t, invalid_per_plane=(det >= 0).sum(axis=(1, 2)).tolist()))
    return dict(z=planes, samples_per_plane=len(axis)**2, snapshots=result)


def derivatives(orbit, t, point, h=1e-4):
    if not np.isfinite(h) or h <= 0:
        raise ValueError("Positive derivative spacing required")
    offsets = h*np.eye(3)
    dt = (metric(orbit, t+h, point)-metric(orbit, t-h, point))/(2*h)
    dx = (metric(orbit, t, point+offsets)-metric(orbit, t, point-offsets))/(2*h)
    return np.concatenate([dt[None], dx])
