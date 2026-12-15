"""CPU pencil-beam tests only. No pixel is labelled captured."""
from concurrent.futures import ProcessPoolExecutor
from enum import IntEnum

import numpy as np

from engines.binary_black_hole.physics.candidates import Candidate
from engines.binary_black_hole.physics.orbit import EARLIEST
from engines.binary_black_hole.physics.ray import tetrad


class Status(IntEnum):
    CAUSAL_BOUNDARY_UNCERTAIN = 0
    ESCAPED = 1
    EMISSION_HIT = 2
    CAPTURED_VALIDATED = 3
    METRIC_INVALID = 4
    TIME_DOMAIN_EXCEEDED = 5
    INTEGRATION_FAILED = 6


def sample(model, t, x):
    try:
        return model.raw(t, x)
    except ValueError:
        # Isolate the offending disk point without dropping the other rays.
        if len(x) == 1:
            return np.zeros((*x.shape[:-1], 4, 4))
        mid = len(x)//2
        return np.concatenate([sample(model, t, p) for p in (x[:mid], x[mid:])])


def rhs(model, t, y, status):
    h = .0001
    if t-h < EARLIEST:
        status[status == 0] = Status.TIME_DOMAIN_EXCEEDED
        return np.zeros_like(y), np.zeros(len(y)), np.zeros(len(y))
    offsets = np.vstack([np.zeros(3), np.eye(3)*h, -np.eye(3)*h])
    x, cov = y[:, :3], y[:, 3:]
    blocks = sample(model, t, x[:, None]+offsets)
    plus, minus = sample(model, t+h, x), sample(model, t-h, x)
    determinants = np.column_stack([np.linalg.det(v) for v in (blocks, plus, minus)])
    valid = (np.isfinite(determinants) & (determinants < 0)).all(1)
    status[(status == 0) & ~valid] = Status.METRIC_INVALID
    g = blocks[:, 0].copy()
    g[~valid] = np.diag([-1., 1., 1., 1.])
    inv = np.linalg.inv(g)
    k = np.einsum("nij,nj->ni", inv, cov)
    d = np.concatenate([(plus-minus)[:, None], blocks[:, 1:4]-blocks[:, 4:]], axis=1)/(2*h)
    dp = .5*np.einsum("ni,naij,nj->na", k, d, k)
    energy = k[:, 0]/np.sqrt(-inv[:, 0, 0])
    bad = (energy <= 0) | ~np.isfinite(energy) | ~np.isfinite(dp).all(1)
    status[(status == 0) & bad] = Status.INTEGRATION_FAILED
    active = status == 0
    dy, residual = np.zeros_like(y), np.zeros(len(y))
    dy[active] = np.column_stack([k[:, 1:], dp])[active]/k[active, :1]
    residual[active] = abs(np.sum(k[active]*cov[active], axis=1))/energy[active]**2
    return dy, energy, residual


def pencil(model, time, steps):
    pos = np.array([9., 0., .35])
    g = model.metric(time, pos)
    e = tetrad(g)
    angles = np.linspace(-.95, .95, 41)
    k = e[0] + np.cos(angles[:, None])*e[1] - np.sin(angles[:, None])*e[2]
    state = np.column_stack([np.tile(pos, (len(k), 1)), k@g])
    status = np.zeros(len(k), dtype=int)
    peak = np.zeros(len(k))
    energies = np.ones(len(k))
    times = np.full(len(k), float(time))
    h = -36./steps
    for i in range(steps+1):
        indices = np.flatnonzero(status == 0)
        if not len(indices):
            break
        y, flags = state[indices], status[indices]
        t = time+i*h
        f1, energy, err = rhs(model, t, y, flags)
        peak[indices] = np.maximum(peak[indices], err)
        energies[indices] = energy
        times[indices] = t
        if i < steps:
            f2 = rhs(model, t+h/2, y+h*f1/2, flags)[0]
            f3 = rhs(model, t+h/2, y+h*f2/2, flags)[0]
            f4 = rhs(model, t+h, y+h*f3, flags)[0]
            new = y+h*(f1+2*f2+2*f3+f4)/6
            # Locate the first finite background crossing by chord interpolation
            # in position, then re-integrate the partial step for p and energy.
            hit = (flags == 0) & (np.linalg.norm(new[:, :3], axis=1) >= 10)
            for j in np.flatnonzero(hit):
                p = y[j, :3]
                d = new[j, :3]-p
                step = h*(np.sqrt((p@d)**2+(100-p@p)*(d@d))-p@d)/(d@d)
                one = slice(j,j+1)
                a, u, tag = f1[one], y[one], flags[one]
                b = rhs(model,t+step/2,u+step*a/2,tag)[0]
                c = rhs(model,t+step/2,u+step*b/2,tag)[0]
                f = rhs(model,t+step,u+step*c,tag)[0]
                end = u+step*(a+2*b+2*c+f)/6
                _, energy, err = rhs(model,t+step,end,tag)
                if tag[0] == 0:
                    idx = indices[j]
                    state[idx] = end[0]
                    times[idx] = t+step
                    energies[idx] = energy[0]
                    peak[idx] = max(peak[idx],err[0])
                    flags[j] = Status.ESCAPED
            state[indices[flags == 0]] = new[flags == 0]
        status[indices] = flags
    return dict(angle=angles, status=status, peak=peak, state=state, energy=energies, t=times)


def case(args):
    o, out, t, name, steps = args
    data = pencil(Candidate(o, name), t, steps)
    np.savez_compressed(out/f"{name}_{t}_{steps}.npz", **data)
    escaped = data["status"] == Status.ESCAPED
    return dict(t=t, model=name, steps=steps,
                counts={s.name:int((data["status"] == s).sum()) for s in Status},
                escaped_below_1e_minus_7=int((escaped & (data["peak"]<1e-7)).sum()),
                max_residual_escaped=float(max(data["peak"][escaped], default=0.)))


def run(o, out):
    tasks = [(o, out, t, name, n) for t in (450, 800, 875, 890, 895, 900, 903)
             for name in ("sks", "adm", "hybrid")
             for n in ((144, 288, 576) if t == 890 else (144,))]
    with ProcessPoolExecutor(max_workers=4) as pool:
        return list(pool.map(case, tasks))
