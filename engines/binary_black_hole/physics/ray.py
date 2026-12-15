"""CPU FP64 past-light-cone segment. No inference of capture or escape."""
import numpy as np

from .metric import FLAT, derivatives, metric


def tetrad(g):
    inverse = np.linalg.inv(g)
    frame = np.zeros((4, 4))
    frame[0] = -inverse[:, 0] / np.sqrt(-inverse[0, 0])
    frame[1:, 1:] = np.linalg.inv(np.linalg.cholesky(g[1:, 1:]))
    return frame


def trace(orbit, time, duration, steps, point=(16., 4., 5.), direction=(-1., 0., 0.)):
    if steps < 1 or duration <= 0 or not np.isfinite(duration):
        raise ValueError("Invalid segment")
    g = metric(orbit, time, point)
    frame = tetrad(g)
    sight = np.asarray(direction, dtype=float)
    if not np.isfinite(sight).all() or np.linalg.norm(sight) == 0:
        raise ValueError("Invalid local direction")
    p = g @ (frame[0] - sight @ frame[1:] / np.linalg.norm(sight))
    state = np.r_[point, p]
    times = np.linspace(time, time-duration, steps+1)
    rows = []

    def rhs(t, y):
        x, cov = y[:3], y[3:]
        k = np.linalg.solve(metric(orbit, t, x), cov)
        if k[0] <= 0:
            raise ValueError("Past-directed momentum")
        dp = .5 * (k @ derivatives(orbit, t, x) @ k)
        return np.r_[k[1:], dp] / k[0]

    for i, t in enumerate(times):
        g = metric(orbit, t, state[:3])
        cov = state[3:]
        energy = -cov @ tetrad(g)[0]
        if energy <= 0 or not np.isfinite(state).all():
            raise ValueError("Invalid local photon energy")
        residual = abs(cov @ np.linalg.solve(g, cov)) / energy**2
        rows.append(np.r_[t, state, energy, residual])
        if i < steps:
            h = times[i+1]-t
            k1 = rhs(t, state)
            k2 = rhs(t+h/2, state+h*k1/2)
            k3 = rhs(t+h/2, state+h*k2/2)
            k4 = rhs(t+h, state+h*k3)
            state += h*(k1+2*k2+2*k3+k4)/6
    return np.array(rows), float(np.max(abs(frame @ metric(orbit, time, point) @ frame.T - FLAT)))
