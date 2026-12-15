"""Future-directed +z null geodesic from the binary midpoint, not a capture test."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

from engines.binary_black_hole.physics.candidates import Candidate
from engines.binary_black_hole.physics.orbit import Orbit, blend
from engines.binary_black_hole.physics.ray import tetrad
from .compare import SAMPLE, MODELS
from .rays import rhs, Status


def forward(case):
    name, t, h = case
    orbit = Orbit(SAMPLE)
    c = Candidate(orbit, name)
    w = blend((t-orbit.common+8)/11)
    x = (1-w)*np.mean([body[2] for body in orbit.bodies(t)], axis=0)
    row = dict(t=t, step=h, model=name, origin=x.tolist())
    try:
        g = c.metric(t, x)
    except ValueError:
        return dict(**row, status=Status.METRIC_INVALID.name)
    e = tetrad(g)
    y = np.r_[x, g@(e[0]+e[3])][None]
    peak = 0.
    flag = np.zeros(1, dtype=int)
    for i in range(round(32/h)+1):
        now = t+i*h
        a, _, err = rhs(c, now, y, flag)
        peak = max(peak, float(err[0]))
        if flag[0] or i == round(32/h):
            break
        b = rhs(c, now+h/2, y+h*a/2, flag)[0]
        d = rhs(c, now+h/2, y+h*b/2, flag)[0]
        f = rhs(c, now+h, y+h*d, flag)[0]
        if flag[0]:
            break
        yn = y+h*(a+2*b+2*d+f)/6
        if np.linalg.norm(yn[0, :3]) >= 10:
            delta = yn[0, :3]-y[0, :3]
            p = y[0, :3]
            u = (np.sqrt((p@delta)**2+(100-p@p)*(delta@delta))-p@delta)/(delta@delta)
            now += h*u
            y = y+u*(yn-y)
            flag[0] = Status.ESCAPED
            break
        y = yn
    return dict(**row, status=Status(flag[0]).name, peak=peak, end_time=now,
                xyz=y[0, :3].tolist(), radius=float(np.linalg.norm(y[0, :3])))


if __name__ == "__main__":
    jobs = [(m,t,h) for t in (875, 890, 895) for m in MODELS for h in (.1, .05, .025)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(forward, jobs))
    with Path(sys.argv[1]).open("x") as stream:
        json.dump(rows, stream, indent=2, allow_nan=False)
