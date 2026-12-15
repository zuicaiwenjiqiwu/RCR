"""E29: CPU FP64 reduced null Hamiltonian. No physical capture status."""
import numpy as np

from engines.binary_black_hole.physics.orbit import EARLIEST
from engines.binary_black_hole.physics.ray import tetrad
from experiments.binary_black_hole.causal.rays import sample, Status
from experiments.binary_black_hole.round3_optics.long_trace import direction, FIELD, POSITION, RADIUS

DX = 1.e-4
OFFSETS = np.vstack((np.zeros(3), np.eye(3), -np.eye(3))) * DX


class View:
    """Rotate the whole coordinate system, including the sky sphere, before tetrad construction."""
    def __init__(self, model, angle):
        self.model = model
        c, s = np.cos(angle), np.sin(angle)
        self.r = np.eye(4)
        self.r[1:3, 1:3] = [[c, -s], [s, c]]

    def raw(self, t, x):
        return self.r.T @ self.model.raw(t, np.asarray(x) @ self.r[1:, 1:].T) @ self.r

    def metric(self, t, x):
        return self.r.T @ self.model.metric(t, np.asarray(x) @ self.r[1:, 1:].T) @ self.r


def initial(model, time, uv, position=POSITION, field=FIELD, azimuth=0.):
    """Future null covector of unit camera energy, integrated to decreasing time."""
    g = (View(model, azimuth) if azimuth else model).metric(time, position)
    e = tetrad(g)
    p = ((e[0] - direction(uv, field).reshape(-1, 3) @ e[1:]) @ g)[:, 1:]
    scale = np.linalg.norm(p, axis=1)
    return np.column_stack((np.broadcast_to(position, p.shape), p / scale[:, None], np.log(scale)))


def null_data(g, q):
    """Return k^mu/P and log(E_n/P); never form exp(L)."""
    gi = np.linalg.inv(g[:, 1:, 1:])
    v = (gi @ q[..., None])[..., 0]
    beta = (gi @ g[:, 1:, :1])[..., 0]
    alpha2 = np.sum(g[:, 0, 1:] * beta, axis=1) - g[:, 0, 0]
    energy2 = np.sum(q * v, axis=1)
    kt = np.sqrt(energy2 / alpha2)
    return np.column_stack((kt, v - kt[:, None] * beta)), .5 * np.log(energy2)


def rhs(model, t, y, flags):
    """Coordinate-time derivative of x,q,L. d_i g evaluated at fixed t."""
    if t < EARLIEST:
        flags[flags == 0] = Status.TIME_DOMAIN_EXCEEDED
        return np.zeros_like(y)
    blocks = sample(model, t, y[:, None, :3] + OFFSETS)
    valid = (np.linalg.det(blocks) < 0).all(axis=1) & np.isfinite(blocks).all(axis=(1, 2, 3))
    flags[(flags == 0) & ~valid] = Status.METRIC_INVALID
    good = flags == 0
    dy = np.zeros_like(y)
    if good.any():
        z = blocks[good]
        q = y[good, 3:6]
        k, _ = null_data(z[:, 0], q)
        dg = (z[:, 1:4] - z[:, 4:]) / (2 * DX)
        force = .5 * np.einsum("ni,naij,nj->na", k, dg, k) / k[:, :1]
        dlog = np.sum(q * force, axis=1)
        dy[good] = np.column_stack((k[:, 1:] / k[:, :1], force - q * dlog[:, None], dlog))
        bad = ~np.isfinite(dy).all(axis=1)
        flags[bad] = Status.INTEGRATION_FAILED
        dy[bad] = 0.
    return dy


def trace(model, time, uv, *, budget=160., step=.25, position=POSITION, field=FIELD,
          radius=RADIUS, azimuth=0.):
    """Status 0 means unresolved at budget; 1 means a finite sphere, not infinity."""
    if (not np.isfinite([budget, step, time, field, radius, azimuth]).all()
            or min(step, budget, field) <= 0 or not np.linalg.norm(position) < radius
            or abs(budget / step - round(budget / step)) > 1.e-9 or time < EARLIEST):
        raise ValueError("Expected a valid camera, positive step and divisible budget")
    if azimuth:
        model = View(model, azimuth)
    shape = np.shape(uv)[:-1]
    state = initial(model, time, uv, position, field)
    n = len(state)
    status = np.zeros(n, dtype=np.int8)
    elapsed, peak = np.zeros(n), np.zeros(n)
    log_energy = np.full(n, np.nan)
    h = -step
    for i in range(round(budget / step)):
        ids = np.flatnonzero(status == 0)
        if not len(ids):
            break
        t, old, flags = time + i*h, state[ids], status[ids]
        a = rhs(model, t, old, flags)
        b = rhs(model, t+h/2, old+h*a/2, flags)
        c = rhs(model, t+h/2, old+h*b/2, flags)
        d = rhs(model, t+h, old+h*c, flags)
        new = old + h/6*(a+2*b+2*c+d)
        norm = np.linalg.norm(new[:, 3:6], axis=1)
        bad = ~np.isfinite(new).all(axis=1) | (norm <= 0)
        flags[(flags == 0) & bad] = Status.INTEGRATION_FAILED
        ok = flags == 0
        peak[ids[ok]] = np.maximum(peak[ids[ok]], abs(norm[ok]-1))
        new[ok, 3:6] /= norm[ok, None]
        hit = ok & (np.linalg.norm(new[:, :3], axis=1) >= radius)
        for j in np.flatnonzero(hit):
            p, v = old[j, :3], new[j, :3] - old[j, :3]
            z, r = p@v, radius**2 - p@p
            f = r / (np.sqrt(z*z + r*(v@v)) + z)
            end = old[j] + f*(new[j]-old[j])
            end[3:6] /= np.linalg.norm(end[3:6])
            try:
                g = model.metric(t+h*f, end[:3])
                log_e = end[6] + null_data(g[None], end[None, 3:6])[1][0]
            except (ValueError, np.linalg.LinAlgError):
                flags[j] = Status.METRIC_INVALID
                continue
            if not np.isfinite(log_e):
                flags[j] = Status.INTEGRATION_FAILED
                continue
            k = ids[j]
            flags[j] = Status.ESCAPED
            state[k], elapsed[k], log_energy[k] = end, (i+f)*step, log_e
        status[ids] = flags
        live = ids[flags == 0]
        state[live], elapsed[live] = new[flags == 0], (i+1)*step
    left = np.flatnonzero(status == 0)
    if len(left):
        g = sample(model, time-budget, state[left, :3])
        good = np.linalg.det(g) < 0
        status[left[~good]] = Status.METRIC_INVALID
        k = left[good]
        log_energy[k] = state[k, 6] + null_data(g[good], state[k, 3:6])[1]
    frequency = np.full(n, np.nan)
    hit = status == Status.ESCAPED
    with np.errstate(over="ignore", under="ignore"):
        frequency[hit] = np.exp(-log_energy[hit])
    frequency[(frequency <= 0) | ~np.isfinite(frequency)] = np.nan
    return dict(state=state.reshape((*shape, 7)), elapsed=elapsed.reshape(shape),
                status=status.reshape(shape), log_energy=log_energy.reshape(shape),
                frequency=frequency.reshape(shape), peak_q_drift=peak.reshape(shape))
