"""A 3D local portion of the outgoing Schwarzschild null-plane control, r0=1."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from engines.binary_black_hole.physics.metric import FLAT, kerr_term
from ..round4_horizon.pinch import reference
from ..round4_horizon.solver import coefficients, rhs
from .patch import coords


def plane(q, time):
    """Start at infinity using u=1/r and retarded time T=t_S-r-log(r-1)."""
    def ray(phi, y):
        u, v, _ = y
        return v, -u+1.5*u*u, -q/(1+q*v)

    def at_time(phi, y):
        u = max(y[0], 1.e-12)
        return y[2]+1/u+2*np.log(1/u-1)-time

    at_time.terminal = True
    a = solve_ivp(ray, (0.,np.pi), (0.,1/q,0.), events=at_time,
                  max_step=.015, rtol=1e-11, atol=1e-13)
    if not a.success or not a.t_events[0].size:
        return None
    phi = a.t_events[0][0]
    r = 1/a.y_events[0][0,0]
    return r*np.cos(phi), r*np.sin(phi)


def seed(age=.35):
    ref = reference()
    target = ref["ts"]+np.log(ref["rs"]-1)
    points = [plane(q,target+age) for q in np.linspace(2.25,3.4,151)]
    z,rho = np.array([p for p in points if p is not None]).T
    if not np.all(np.diff(z)<0):
        raise ValueError("folded seed")
    return ref, CubicSpline(z[::-1], rho[::-1], extrapolate=False)


def study(n, ref, front, age=.35, half=.45):
    # Even transverse grid; axis intersects the middle of a four-cell face.
    transverse = np.linspace(-half,half,n)
    dx = transverse[1]-transverse[0]
    z = np.arange(-n//2,n//2+1)*dx-ref["rs"]
    x = coords([transverse,transverse,z])
    f = np.hypot(x[...,0],x[...,1])-front(x[...,2])
    if not np.isfinite(f).all():
        raise ValueError("seed does not cover patch")
    val = coefficients(FLAT+kerr_term(x,.5,0.,np.zeros(3),np.zeros(3)))
    h = .60*dx/val[-1]
    t = 0.
    # Finite test: locate zero at fixed z=-r*, not the first split in KS time.
    i = n//2
    def probe(y):
        return float(y[i,i,i])

    while t < age+.2:
        y = f+h*rhs(f, dx, val)
        z1 = .75*f+.25*(y+h*rhs(y, dx, val))
        g = (f+2*(z1+h*rhs(z1, dx, val)))/3
        if probe(f) < 0 <= probe(g):
            dt = t+h*(-probe(f))/(probe(g)-probe(f))
            return dict(n=n, dx=dx, elapsed=dt, error=dt-age, axis_offset=dx/np.sqrt(2))
        t += h
        f = g
    return dict(n=n, dx=dx, elapsed=None, error=None)


if __name__ == "__main__":
    ref, front = seed()
    print(ref,front.x[[0,-1]],flush=True)
    values=[study(n,ref,front) for n in (16,24,32)]
    print(values)
    with Path(sys.argv[1]).open("x",encoding="utf8") as out:
        json.dump(dict(reference=ref, values=values),out,indent=2,allow_nan=False)
        out.write("\n")
