"""Independent midpoint check using reduced Hamiltonian and disk proximity event."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import solve_ivp

from engines.binary_black_hole.physics.candidates import Candidate
from engines.binary_black_hole.physics.orbit import Orbit, blend
from engines.binary_black_hole.physics.ray import tetrad
from ..horizons.run import rhs
from .compare import SAMPLE
from .rays import Status


def check(job):
    name, t, rtol = job
    o = Orbit(SAMPLE)
    c = Candidate(o, name)
    def weight(now):
        return blend((now-o.common+8)/11)
    x = (1-weight(t))*np.mean([body[2] for body in o.bodies(t)], axis=0)
    g = c.metric(t, x)
    frame = tetrad(g)
    initial = np.r_[x, (g@(frame[0]+frame[3]))[1:]]

    def near_disk(now, y):
        w = weight(now)
        bodies = o.bodies(now)
        centers = [((1-w)*b[2], abs((1-w)*b[1]+w*o.chi*o.mf)) for b in bodies]
        if not centers:
            centers = [(np.zeros(3), o.chi*o.mf)]
        # Euclidean distance to disks in global coordinates is a conservative
        # lower bound for the boosted spatial distance (planar boost).
        return min(np.hypot(max(np.linalg.norm(y[:2]-p[:2])-a,0),y[2])
                   for p,a in centers)-.05

    def sphere(now, y):
        return np.linalg.norm(y[:3])-10

    near_disk.terminal = sphere.terminal = True
    result = dict(model=name, t=t, rtol=rtol)
    try:
        sol = solve_ivp(lambda now,y:rhs(c.metric,now,y[None])[0], (t,t+32), initial,
                        rtol=rtol, atol=rtol*.01, max_step=.2, method="DOP853",
                        events=(near_disk,sphere))
    except (ValueError, np.linalg.LinAlgError) as err:
        return dict(**result, status=Status.INTEGRATION_FAILED.name, reason=str(err))
    why = "disk_proximity" if len(sol.t_events[0]) else "duration_limit"
    status = Status.CAUSAL_BOUNDARY_UNCERTAIN
    if len(sol.t_events[1]):
        status, why = Status.ESCAPED, "outer_sphere"
    if not sol.success:
        status, why = Status.INTEGRATION_FAILED, sol.message
    return dict(**result, status=status.name, reason=why, end_time=sol.t[-1],
                xyz=sol.y[:3,-1].tolist(), evaluations=sol.nfev)


if __name__ == "__main__":
    jobs = [(m,t,r) for t in (875,890,895) for m in ("adm","hybrid") for r in (1e-7,1e-9)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(check, jobs))
    with Path(sys.argv[1]).open("x") as stream:
        json.dump(rows,stream,indent=2,allow_nan=False)
