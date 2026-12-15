"""Signed-distance wormholes, G=c=throat radius=1, signature (-+++).

Metric: -dt²+dl²+R(l)²[dθ²+sin²θ(dφ-ωdt)²]. The rotating fixture
R²=1+l², ω=2J/R³ is Teo-type, not Teo's Eq. 26 or a Kerr hole.
Observer at θ=π/2, φ=0; orthonormal ZAMO basis (∂t+ω∂φ, ∂l, ∂φ/R,
-∂θ/R). Rays are specified by the direction *to* a source in the moving
camera. k is future directed with camera frequency 1. Trace toward the
past. Both skies use the same angular axes; l changes sign, not latitude.

See docs/research/EQUATION_REGISTRY.md. Only the radial quadrature uses
separability. It does not generalize to arbitrary axisymmetric metrics.
"""
import numpy as np
from scipy.integrate import solve_ivp
from .types import OK, TRAPPED, UNRESOLVED, RayResult
from .observer import _launch
from .metrics import _dneg_r
from .quadrature import _batch, _scalar, _sky, _dneg_batch, _dneg_ref

def trace(directions, *, l=2.5, spin=.12, beta=0., model='teo',
          tol=2e-7, max_order=192, reference=False, chunk=4096,
          half_length=.5, width=.05):
    """Map camera directions (...,3) to asymptotic sky positions.

    Static 'ellis' or 'dneg' disables rotation. Dneg defaults to R01 Fig 7
    (ρ=1, 2a=1, W=.05). Positive radial beta increases signed l.
    g assumes stationary emitters at infinity. For separated quadrature
    null_error measures the launch residual (radial constraint imposed
    algebraically). reference=True measures max drift with scalar DOP853.
    Failure: universe=0; direction is a safe placeholder, never shade it.
    """
    n = np.asarray(directions, dtype=float)
    if n.ndim == 0 or n.shape[-1] != 3 or not np.isfinite(n).all():
        raise ValueError("finite (..., 3) directions required")
    shape = n.shape[:-1]
    n = n.reshape(-1, 3)
    norm = np.linalg.norm(n, axis=1)
    if np.any(norm == 0):
        raise ValueError("zero direction")
    if model not in ('teo', 'ellis', 'dneg'):
        raise ValueError("model must be teo, ellis or dneg")
    j = float(spin) if model == 'teo' else 0.
    if not np.isfinite([l, j, tol]).all() or abs(j) >= .5 or tol <= 0 or chunk < 1 or max_order < 24:
        raise ValueError("expected finite l, |spin|<0.5, positive tolerance/chunk and max_order>=24")
    if model == 'dneg':
        if not np.isfinite([width, half_length]).all() or width <= 0 or half_length < 0:
            raise ValueError("expected positive Dneg width and nonnegative half_length")
        # R01 (7), not the misprint in endnote 19.
        M = width / 1.42952681918
        r = _dneg_r(max(abs(l)-half_length, 0.), M)
    else:
        r = np.hypot(l, 1.)
    p, y, z, B, a, g, err = _launch(n/norm[:, None], l, j, beta, r)
    side = 1 if l >= 0 else -1
    count = len(B)
    u = np.zeros(count, np.int8)
    status = np.full(count, UNRESOLVED, np.int8)
    angles = np.zeros((count, 2))
    steps = np.zeros(count, np.int32)
    change = np.zeros(count)
    if not reference:
        for start in range(0, count, chunk):
            k = slice(start, start+chunk)
            if model == 'dneg':
                u[k], status[k], angles[k], steps[k], change[k] = _dneg_batch(
                    l, p[k], B[k], half_length, M, tol, max_order)
                continue
            u[k], status[k], angles[k], steps[k], change[k] = _batch(
                np.arctan(abs(l)), p[k], B[k], a[k], j, side, tol, max_order)
    for i in np.flatnonzero(status == UNRESOLVED):
        rtol = max(3e-14, min(tol*.01, 1.e-11))
        if model == 'dneg':
            u[i], angles[i], steps[i], err[i] = _dneg_ref(
                l, p[i], B[i], half_length, M, min(rtol, 2e-13))
        else:
            u[i], angles[i], steps[i], err[i] = _scalar(l, p[i], B[i], a[i], j, rtol)
        status[i] = OK if u[i] else UNRESOLVED
        change[i] = np.nan  # no quadrature estimate for independent ODE
    u[status != OK] = 0
    angles[status != OK] = 0.
    xyz = _sky(angles, B, y, z)
    return RayResult(xyz.reshape(shape+(3,)), *(x.reshape(shape) for x in
                     (u, g, status, steps, err, change)))


def equatorial_transit(spin, L, *, bound=6., tol=2e-12):
    """Future-directed physical-time fixture: E=1, +bound → −bound."""
    def rhs(t, y):
        l, p, time, phi = y
        r = np.hypot(l, 1.)
        w = 2*spin/r**3
        U = 1-w*L
        return p, l*(L*L/r**4+3*w*L*U/r**2), U, L/r**2+w*U

    def crossing(t, y):
        return y[0]+bound
    crossing.terminal = True
    r0 = np.hypot(bound, 1.)
    p0 = -np.sqrt((1-2*spin*L/r0**3)**2 - (L/r0)**2)
    sol = solve_ivp(rhs, (0., 40*bound), (bound, p0, 0., 0.),
                    method='DOP853', rtol=tol, atol=tol*.1, events=crossing)
    if sol.status != 1:
        raise ValueError('no transit found')
    return np.array([sol.t[-1], sol.y[2, -1], sol.y[3, -1]])
