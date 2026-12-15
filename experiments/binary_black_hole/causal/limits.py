"""Deterministic analytic controls, G=c=M=1. No orbit dataset required."""
from dataclasses import dataclass

import numpy as np

from engines.binary_black_hole.physics.candidates import Candidate
from engines.binary_black_hole.physics.metric import FLAT

MODELS = ("sks", "adm", "hybrid")


@dataclass
class Static:
    d: float
    chi: float = 0.
    common = 100.
    mf = 1.

    def bodies(self, t):
        return [(.5, self.chi, np.array([x, 0., 0.]), np.zeros(3))
                for x in (-self.d/2, self.d/2)]


def midpoint():
    rows = []
    for d in (10., 8., 6., 5., 4., 3., 2.):
        row = dict(d=d, Q=float(Candidate(Static(d)).q(0., np.zeros(3))))
        for model in MODELS:
            g = Candidate(Static(d), model).raw(0., np.zeros(3))
            speed = np.sqrt(-g[0, 0]/g[1, 1]) if g[0, 0] < 0 else None
            row[model] = dict(g00=float(g[0, 0]), det=float(np.linalg.det(g)),
                              abs_dx_dt=None if speed is None else float(speed))
        rows.append(row)
    return rows


def isolated(a):
    # In oblate KS coordinates x+iy=(r+ia)exp(i phi)sin(theta),
    # the spatial null covector is precisely the unit spherical direction.
    r, theta, phi = np.meshgrid([.3, 1., 2., 8., 30.], [.2, .9, 1.57, 2.7],
                                [-2., 0., .6], indexing="ij")
    x = np.sin(theta)*np.cos(phi)
    y = np.sin(theta)*np.sin(phi)
    z = np.cos(theta)
    p = np.stack([r*x-a*y, r*y+a*x, r*z], axis=-1)
    l = np.stack([np.ones_like(x), x, y, z], axis=-1)
    h = r/(r*r + a*a*z*z)
    expected = FLAT + (2*h)[..., None, None]*l[..., :, None]*l[..., None, :]
    result = dict(a=a, points=r.size)
    for model in MODELS:
        candidate = Candidate(Static(0., a), model)
        # Exercise the two-term construction and the single late-time branch.
        result[model] = {name: float(np.max(abs(candidate.metric(t, p)-expected)))
                         for name, t in (("coincident_max_abs", 0.), ("single_max_abs", 104.))}
    return result


def weak():
    rows = []
    for d in (64., 128., 256., 512., 1024., 2048.):
        # Fixed angles as d grows, including a nonzero shift off the axis.
        p = d*np.array([[0., 0., 0.], [.1, .3, .2], [-.3, .12, .4]])
        g = {m: Candidate(Static(d), m).metric(0., p) for m in MODELS}
        err = float(np.max(abs(g["adm"]-g["sks"])))
        rows.append(dict(d=d, adm_minus_sks_max_abs=err,
                         hybrid_minus_sks_max_abs=float(np.max(abs(g["hybrid"]-g["sks"]))),
                         order=None if not rows else float(np.log2(rows[-1]["adm_minus_sks_max_abs"]/err))))
    return rows


def run():
    return dict(E01=midpoint(), E02=isolated(0.), E03=isolated(.69), E04=weak())
