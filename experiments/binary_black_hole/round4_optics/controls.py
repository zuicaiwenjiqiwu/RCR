"""Analytic equatorial separatrix controls in M=1 ingoing Kerr-Schild."""
import numpy as np
from scipy.optimize import brentq
from experiments.binary_black_hole.round2_optics.run import Single
from .normalized import initial, trace, null_data


def impact(model, y):
    g = model.metric(0., y[:3])
    k, _ = null_data(g[None], y[None, 3:6])
    p = g @ k[0]
    return (y[0]*p[2] - y[1]*p[1]) / -p[0]


def critical(spin, sign):
    if spin == 0.:
        return sign * np.sqrt(27.)
    r = 2 * (1 + np.cos((2./3) * np.arccos(-sign * spin)))
    return (r*r*(r-3) + spin*spin*(r+1)) / (spin*(1-r))


def control(spin, step=.125, budget=120., delta=.002):
    m = Single(spin)
    pos = (9., 0., 0.)
    uv, targets = [], []
    for sign in (1, -1):
        for mult in (1-delta, 1+delta):
            b = critical(spin, sign)*mult
            u = brentq(lambda u: impact(m, initial(m, 0., (u, 0.), pos)[0]) - b, -2., 2.)
            uv.append([u, 0.])
            targets.append(b)
    a = trace(m, 0., uv, position=pos, budget=budget, step=step)
    # At z=0 Kerr-Schild Cartesian radius squared is r_BL^2+a^2.
    r = np.sqrt(np.sum(a["state"][:, :2]**2, axis=1) - spin**2)
    delta_r = r[::2] - (1 + np.sqrt(1-spin**2))
    return dict(spin=spin, step=step, budget=budget, fractional_offset=delta,
                impact_targets=targets, uv=uv, status=a["status"].tolist(),
                inner_radius_offset=delta_r.tolist(), log_energy=a["log_energy"].tolist(),
                outer_impact_errors=[impact(m, a["state"][j]) - targets[j] for j in (1, 3)])
