"""E13/E14: CPU FP64 local geometry in M=1 units; no field evolution."""
import numpy as np

from engines.binary_black_hole.physics.metric import FLAT
from ..causal.curvature import ricci

E = np.einsum


def _sample(model, t, p):
    """Do not lose an entire batch to one excluded Kerr disk."""
    try:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            return model.raw(t, p)
    except ValueError as exc:
        if str(exc) != "Kerr coordinate disk":
            raise
        if len(p) == 1:
            return np.full((1, 4, 4), np.nan)
        mid = len(p)//2
        return np.concatenate((_sample(model, t, p[:mid]), _sample(model, t, p[mid:])))


def _stencil(model, t, p, h):
    # Flag bits: 1/2 singular/nonfinite vs non-Lorentzian at center,
    # 4/8 the same failures at ANY of the other 32 stencil sites.
    flags = np.zeros(len(p), dtype=np.uint8)

    def sample(offset, scale=4):
        g = _sample(model, t+offset[0], p+offset[1:])
        with np.errstate(invalid="ignore", over="ignore"):
            det = np.linalg.det(g)
        flags[~np.isfinite(det)] |= scale
        flags[np.isfinite(det) & (det >= 0)] |= 2*scale
        return g

    g = sample(np.zeros(4), 1)
    d = np.empty((len(p), 4, 4, 4))
    dd = np.empty((len(p), 4, 4, 4, 4))
    axes = h*np.eye(4)
    for i, u in enumerate(axes):
        a, b = sample(u), sample(-u)
        d[:, i] = (a-b)/(2*h)
        dd[:, i, i] = (a+b-2*g)/h**2
        for j, v in enumerate(axes[:i]):
            dd[:, i, j] = dd[:, j, i] = (
                sample(u+v)-sample(u-v)-sample(v-u)+sample(-u-v))/(4*h*h)
    return flags, g, d, dd


def _local(g, d, dd):
    inv = np.linalg.inv(g)
    gamma, dg = g[:, 1:, 1:], d[:, 1:, 1:, 1:]
    gi = np.linalg.inv(gamma)
    alpha = 1/np.sqrt(-inv[:, 0, 0])
    normal = -inv[:, :, 0]*alpha[:, None]
    frame = np.zeros_like(g)
    frame[:, 0] = normal
    frame[:, 1:, 1:] = np.linalg.inv(np.linalg.cholesky(gamma))
    frame_t = frame.swapaxes(1, 2)
    ortho = abs(frame @ g @ frame_t - FLAT).max(axis=(1, 2))

    # Direct 3+1 quantities, separately from 4D Ricci projections.
    lower = .5*(dg.transpose(0, 3, 1, 2)+dg.transpose(0, 3, 2, 1)-dg)
    shift = E('nij,nj->ni', gi, g[:, 0, 1:])
    db = d[:, 1:, 0, 1:]-E('nk,nkij->nij', shift, lower)
    k = (db + db.swapaxes(1, 2)-d[:, 0, 1:, 1:])/(2*alpha[:, None, None])
    mixed = gi @ k
    trace = E('nii->n', mixed)
    k2 = E('nij,nji->n', mixed, mixed)
    r3 = E('nij,nij->n', gi, ricci(gamma, dg, dd[:, 1:, 1:, 1:, 1:]))
    grad_log_alpha = .5*(E('nij,nkij->nk', inv, d[:, 1:]) - E('nij,nkij->nk', gi, dg))

    r = ricci(g, d, dd)
    local = frame @ r @ frame_t
    scalar = E('nij,ij->n', local, FLAT)
    einstein = local - .5*scalar[:, None, None]*FLAT
    ham = 2*einstein[:, 0, 0]
    momentum = -E('ni,nij->nj', normal, r[:, :, 1:])
    # k = e0 +/- ei at fixed local energy 1, not a search over the whole sky.
    diag = np.diagonal(local, axis1=1, axis2=2)
    transverse = diag[:, :1]+diag[:, 1:]
    rkk = np.column_stack((transverse+2*local[:, 0, 1:], transverse-2*local[:, 0, 1:]))
    return dict(alpha=alpha, grad_log_alpha=grad_log_alpha, frame=frame, ortho_error=ortho,
                volume=np.sqrt(np.linalg.det(gamma)), gamma_inv=gi, R3=r3, K=k, K_mixed=mixed,
                K_trace=trace, K_trace_sq=trace**2, K_contract=k2, H_adm=r3+trace**2-k2,
                H=ham, momentum=momentum, momentum_norm=np.linalg.norm(local[:, 0, 1:], axis=1),
                Ricci=local, epsilon_R=np.linalg.norm(local, axis=(1, 2)), R4=scalar,
                Einstein=einstein, T_eff=einstein/(8*np.pi), Rkk_axes=rkk)


def diagnostics(model, t, points, h):
    """Rows always refer to input positions. Invalid numerics are NaN, never vacuum."""
    points = np.asarray(points, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all()
            or not len(points) or not np.isfinite(t) or not np.isfinite(h) or h <= 0):
        raise ValueError("Expected finite nonempty (N,3) positions, time and h>0")
    flags, g, d, dd = _stencil(model, t, points, h)
    valid = flags == 0
    arrays = _local(g[valid], d[valid], dd[valid])
    out = {"flags": flags}
    for key, vals in arrays.items():
        if not np.isfinite(vals).all():
            raise ArithmeticError(f"Nonfinite {key} on an accepted stencil")
        data = np.full((len(points), *vals.shape[1:]), np.nan)
        data[valid] = vals
        out[key] = data
    # Center diagnostics remain available even if neighbors invalidate derivatives.
    with np.errstate(invalid="ignore"):
        out["det_g"] = np.linalg.det(g)
    return out


def _norm(v, inv):
    return np.sqrt(E('ni,nij,nj->n', v, inv, v))


def decompose(sks, adm):
    """Compare fixed coordinates and shared gamma,beta. NaNs propagate outside intersection."""
    f = sks["alpha"]/adm["alpha"]
    df = f[:, None]*(sks["grad_log_alpha"]-adm["grad_log_alpha"])
    term = sks["K_mixed"]-sks["K_trace"][:, None, None]*np.eye(3)
    extra = E("nj,nji->ni", df, term)
    scaled = f[:, None]*sks["momentum"]
    predicted = scaled+extra
    h_pred = sks["R3"]+f*f*(sks["K_trace_sq"]-sks["K_contract"])
    inv = sks["gamma_inv"]
    return dict(f=f, grad_f=df, momentum_scaled=scaled, momentum_extra=extra,
                momentum_extra_norm=_norm(extra, inv),
                momentum_defect=_norm(adm["momentum"]-predicted, inv),
                K_defect=np.max(abs(adm["K"]-f[:, None, None]*sks["K"]), axis=(1, 2)),
                H_prediction=h_pred, H_defect=adm["H"]-h_pred,
                H_change=abs(adm["H"])-abs(sks["H"]),
                momentum_change=adm["momentum_norm"]-sks["momentum_norm"])
