"""E25 slice MOTS stability via proper-normal displacement; no causal labels."""
import numpy as np
from scipy.linalg import eig

from .run import expansion, H
from .spectral import grid, frame, geometry, harmonics
from ..residuals.diagnostics import diagnostics


def _direction(metric, t, x, df):
    gamma = metric(t, x)[:, 1:, 1:]
    s = np.linalg.solve(gamma, df[..., None])[..., 0]
    norm = np.sqrt(np.einsum("ni,ni->n", s, df))
    return df/norm[:, None]


def principal(metric, t, center, coeff, L, n, delta=1.e-5, h=H):
    """Project dTheta/dr and proper radial displacement onto real harmonics."""
    if not (n > L >= 0 and delta > 0 and h > 0):
        raise ValueError("Invalid angular quadrature or step")
    degree = int(np.sqrt(len(coeff)))-1
    if (degree+1)**2 != len(coeff):
        raise ValueError("Invalid surface coefficients")
    z, phi, w = grid(n, .375)
    b = frame(z, phi)
    j = harmonics(degree, z, phi)@coeff
    y = harmonics(L, z, phi)
    x, df, _ = geometry(center, b, j)
    factor = np.einsum("ni,ni->n", b[:, :, 0], _direction(metric, t, x, df))
    if not np.isfinite(factor).all() or np.min(factor) <= 0:
        raise ValueError("Radial variation is not outward")
    jac = np.zeros_like(y[0])
    for i in range(6):
        step = delta*np.maximum(1., abs(j[i]))
        dj = np.zeros_like(j)
        dj[i] = step
        derivative = (expansion(metric, t, *geometry(center, b, j+dj), h)
                      - expansion(metric, t, *geometry(center, b, j-dj), h))/(2*step)
        jac += derivative[:, None]*y[i]
    projection = y[0].T * w
    a, mass = projection@jac, projection@(factor[:, None]*y[0])
    eigenvalues, modes = eig(a, mass)
    order = np.argsort(eigenvalues.real)
    idx = int(order[0])
    v = modes[:, idx]
    # Accept principal candidate only if lowest eigenvalue is isolated real
    # and its eigenfunction has one sign on an independent angular grid.
    zc, pc, _ = grid(n+5, .625)
    phi = harmonics(L, zc, pc)[0]@v.real
    if phi.mean() < 0:
        phi = -phi
    gap = float(eigenvalues[order[1]].real-eigenvalues[idx].real) if len(order) > 1 else None
    one_signed = bool(phi.min() > 0 and abs(eigenvalues[idx].imag) < 1e-8
                      and (gap is None or gap > 1e-7))
    err = np.linalg.norm(a@v-eigenvalues[idx]*(mass@v))
    return dict(L=L, n=n, delta=delta, h=h, eigenvalue=float(eigenvalues[idx].real),
                imaginary=float(eigenvalues[idx].imag), gap=gap, one_signed=one_signed,
                min_max_mode_ratio=float(phi.min()/np.max(abs(phi))), algebraic_error=float(err),
                min_normal_projection=float(factor.min()))


def null_energy(model, t, center, coeff, L, n, h):
    """Area-weighted effective stress in outgoing k=n+s, Eulerian energy one."""
    z, phi, w = grid(n, .625)
    b = frame(z, phi)
    j = harmonics(L, z, phi)@coeff
    x, df, _ = geometry(center, b, j)
    s = _direction(model.metric, t, x, df)
    d = diagnostics(model, t, x, h)
    ok = d["flags"] == 0
    k = np.column_stack((np.ones(len(x)), np.einsum("nij,nj->ni", d["frame"][:, 1:, 1:], s)))
    null_defect = np.abs((k[ok, 1:]**2).sum(1)-1)
    val = np.einsum("ni,nij,nj->n", k[ok], d["Ricci"][ok], k[ok])/(8*np.pi)
    tangents = b[:, :, 1:]*j[0, :, None, None]+b[:, :, :1]*j[1:3].T[:, None]
    q = tangents.transpose(0, 2, 1)@model.metric(t, x)[:, 1:, 1:]@tangents
    w *= np.sqrt(np.linalg.det(q))
    return dict(n=n, h=h, value=val, weights=w[ok], valid=ok,
                max_null_defect=float(null_defect.max(initial=0.)))
