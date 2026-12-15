"""E16 real orthonormal spherical harmonics and damped Gauss-Newton MOTS fit.

Reuse E07 expansion. No reflection symmetry; angular derivatives are analytic.
The origin is fixed per solve. No assertion of stability or outermost status.
"""
import numpy as np
from scipy.special import gammaln, lpmv

from .run import expansion, H


def grid(n, shift=0.):
    z, w = np.polynomial.legendre.leggauss(n)
    return (np.repeat(z, 2*n), np.tile((np.arange(2*n)+shift)*np.pi/n, n),
            np.repeat(w*np.pi/n, 2*n))


def frame(z, phi):
    s = np.sqrt(1-z*z)
    c, p = np.cos(phi), np.sin(phi)
    return np.stack([np.column_stack(v) for v in
                     [(s*c, s*p, z), (z*c, z*p, -s), (-p, c, 0*z)]], axis=2)


def harmonics(L, z, phi):
    """Return jets [R,R_theta,R_phi/sin,H_tt,H_tp,H_pp] on unit sphere.

    H is the covariant angular Hessian in the orthonormal polar frame.
    Real modes index l(l+1)+m, sine for negative m, Condon-Shortley phase.
    No poles on Gauss grids.
    """
    out = np.empty((6, len(z), (L+1)**2))
    s = np.sqrt(1-z*z)
    for l in range(L+1):
        for m in range(l+1):
            norm = np.sqrt((2*l+1)*(2 if m else 1)/(4*np.pi)
                           * np.exp(gammaln(l-m+1)-gammaln(l+m+1)))
            P = norm*lpmv(m, l, z)
            prev = norm*lpmv(m, l-1, z) if l > m else 0.
            dP = (l*z*P-(l+m)*prev)/s
            pp = z/s*dP-(m/s)**2*P
            parts = [(m, np.cos(m*phi), -m*np.sin(m*phi))]
            if m:
                parts.append((-m, np.sin(m*phi), m*np.cos(m*phi)))
            for k, f, df in parts:
                out[:, :, l*(l+1)+k] = [P*f, dP*f, P*df/s,
                                         (-l*(l+1)*P-pp)*f,
                                         (dP-z/s*P)*df/s, pp*f]
    return out


def geometry(center, basis, jets):
    r, a, b, aa, ab, bb = jets
    if not np.isfinite(jets).all() or np.any(r <= 0):
        raise ValueError("invalid star surface")
    u, theta, phi = basis.transpose(2, 0, 1)
    gradient = u-(a[:, None]*theta+b[:, None]*phi)/r[:, None]
    # Cartesian Hessian of F = |x-C| - R(u), expressed in local polar axes.
    local = np.array([[0*r, a, b], [a, r-aa, -ab], [b, -ab, r-bb]])
    hessian = basis@local.transpose(2, 0, 1)@basis.transpose(0, 2, 1)
    return center+r[:, None]*u, gradient, hessian/r[:, None, None]**2


def circumference(metric, t, center, L, coeff, n, polar):
    """Proper length of the center-relative xz (polar) or xy section."""
    angle = (np.arange(4*n)+.5)*np.pi/(2*n)
    c, s = np.cos(angle), np.sin(angle)
    if polar:
        z, phi = s, np.where(c < 0, np.pi, 0.)
        tangent = np.column_stack((-s, 0*s, c))
    else:
        z, phi = 0*s, angle
        tangent = np.column_stack((-s, c, 0*s))
    B = frame(z, phi)
    jets = harmonics(L, z, phi)@coeff
    point, normal, _ = geometry(center, B, jets)
    dr = -np.sum(normal*tangent, axis=1)
    dx = dr[:, None]*B[:, :, 0]+jets[0, :, None]*tangent
    g = metric(t, point)[:, 1:, 1:]
    return float(2*np.pi*np.sqrt(np.einsum("ni,nij,nj->n", dx, g, dx)).mean())


def measure(metric, t, center, L, coeff, n, h=H):
    """Independent shifted grid: intrinsic area and outgoing expansion."""
    z, p, weights = grid(n, .375)
    B = frame(z, p)
    jets = harmonics(L, z, p)@coeff
    x, grad, hess = geometry(center, B, jets)
    theta = expansion(metric, t, x, grad, hess, h)
    tangents = B[:, :, 1:]*jets[0, :, None, None]+B[:, :, :1]*jets[1:3].T[:, None]
    induced = tangents.transpose(0, 2, 1)@metric(t, x)[:, 1:, 1:]@tangents
    area = float(weights@np.sqrt(np.linalg.det(induced)))
    return dict(n=n, h=h, area=area, Mirr=float(np.sqrt(area/(16*np.pi))),
                length_xy=circumference(metric, t, center, L, coeff, n, False),
                length_xz=circumference(metric, t, center, L, coeff, n, True),
                min_radius=float(jets[0].min()), max_radius=float(jets[0].max()),
                rms=float(np.sqrt(weights@theta**2/(4*np.pi))), peak=float(abs(theta).max()))


def solve(metric, t, center, seed, L=8, iterations=10, h=H):
    """seed: sphere radius, or coefficients from same/lower degree/time."""
    center = np.asarray(center, dtype=float)
    if center.shape != (3,) or not np.isfinite(center).all() or L < 0 or h <= 0:
        raise ValueError("invalid center, degree or derivative spacing")
    c = np.zeros((L+1)**2)
    if np.isscalar(seed):
        c[0] = np.sqrt(4*np.pi)*seed
    else:
        seed = np.asarray(seed)
        if seed.ndim != 1 or int(np.sqrt(seed.size))**2 != seed.size or seed.size > c.size:
            raise ValueError("invalid warm start")
        c[:seed.size] = seed
    n = L+5
    z, p, weights = grid(n)
    B, Y = frame(z, p), harmonics(L, z, p)
    def residual(jets):
        return np.sqrt(weights)*expansion(metric, t, *geometry(center, B, jets), h)
    history = []
    status = "iteration_limit"
    for _ in range(iterations):
        jets = Y@c
        f = residual(jets)
        norm = np.linalg.norm(f)
        history.append(float(norm/np.sqrt(4*np.pi)))
        # Six local partials suffice, independent of the number of modes.
        jac = np.zeros_like(Y[0])
        for k in range(6):
            step = 1e-5*np.maximum(1., abs(jets[k]))
            delta = np.zeros_like(jets)
            delta[k] = step
            partial = (residual(jets+delta)-residual(jets-delta))/(2*step)
            jac += partial[:, None]*Y[k]
        dc, _, rank, _ = np.linalg.lstsq(jac, -f, rcond=None)
        if rank < len(c):
            status = "rank_deficient"
            break
        if np.linalg.norm(dc) <= 1.e-11*np.linalg.norm(c):
            status = "step_tolerance"
            break
        for j in range(13):
            trial = c + dc*2.**(-j)
            try:
                if np.linalg.norm(residual(Y@trial)) < norm:
                    c = trial
                    break
            except (ValueError, np.linalg.LinAlgError):
                continue
        else:
            status = "line_search_stalled"
            break
    check = measure(metric, t, center, L, c, 2*n+1, h)
    return dict(L=L, t=float(t), center=center.tolist(), status=status,
                coefficients=c.tolist(), training_rms_history=history,
                training_rms=float(np.linalg.norm(residual(Y@c))/np.sqrt(4*np.pi)),
                validation=check)
