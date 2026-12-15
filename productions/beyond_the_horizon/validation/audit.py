"""Independent checks of Cartesian KS against the existing RCR spherical solver."""
import json
import math
import os
import subprocess
import numpy as np

from ..timeline import ROOT, read_config, frame_state
from engines.kerr_infall.physics import geometry, solve_worldline


def transformed_metric(a, r, th, psi):
    """Pull Cartesian g back by x+i y=(r+i a) exp(i psi) sin(theta)."""
    z = complex(r, a) * np.exp(1j * psi)
    q = z * math.sin(th)
    X = np.array([0., q.real, q.imag, r*math.cos(th)])
    J = np.eye(4)
    v = (np.exp(1j * psi) * math.sin(th), z*math.cos(th), 1j*q)
    J[1, 1:] = np.real(v)
    J[2, 1:] = np.imag(v)
    J[3, 1:] = [math.cos(th), -r*math.sin(th), 0]
    return J.T @ geometry(X, a)[0] @ J


def analytic_elapsed(cfg, target):
    """Integrate dr/|u^r| directly by quadrature, no connection or ODE solver."""
    a, E, L, r0 = (cfg[key] for key in ("spin", "energy", "lz", "r0"))
    x, weights = np.polynomial.legendre.leggauss(96)
    r = .5*(r0-target)*x + .5*(target+r0)
    radial_potential = ((E*(r*r+a*a)-a*L)**2
                        - (r*r - 2*r + a*a)*(r*r+(L-a*E)**2))
    if not np.all(radial_potential > 0):
        raise AssertionError("Unexpected turning point on the configured plunge")
    return .5*(r0-target) * float(weights @ (r*r / np.sqrt(radial_potential)))


def audit():
    test = [[a, r, th, psi] for a in (0., -.4, .7)
            for r in (2.0001, 2.7, 8.) for th, psi in ((.25, 1.2), (math.pi/2, -2.1))]
    js = """import {metric} from './engines/kerr/src/physics/physics.js';
        import fs from 'node:fs';
        const rows = JSON.parse(fs.readFileSync(0,'utf8'));
        console.log(JSON.stringify(rows.map(([a,r,t,p]) => metric(a,[0,r,t,p]))));"""
    old = json.loads(subprocess.check_output([os.environ.get("RCR_NODE", "node"),
                                              "--input-type=module", "-e", js],
                                             cwd=ROOT, text=True, input=json.dumps(test)))
    err = np.max(np.abs(np.stack([transformed_metric(*v) for v in test]) - old))
    cfg = read_config()
    w = solve_worldline(**cfg["worldline"])
    h = 1 + math.sqrt(1 - cfg["worldline"]["spin"] ** 2)
    dt = abs(analytic_elapsed(cfg["worldline"], h) - w.tau_horizon)
    dt_end = abs(analytic_elapsed(cfg["worldline"], cfg["worldline"]["r_end"]) - w.tau_end)
    frames = [frame_state(w, cfg, 24, n) for n in range(1080)]
    cross = next(row["frame"] for row in frames if row["radius"] <= h + 1e-10)
    defect = max(s["orthonormality_error"] for s in frames)
    if not (err < 2e-12 and max(dt, dt_end) < 1e-6 and defect < 1e-6
            and cross == round(cfg["crossing_s"] * 24)
            and all(a["radius"] > b["radius"] for a, b in zip(frames, frames[1:]))):
        raise AssertionError((err, dt, dt_end, cross, defect))
    return dict(spherical_ks_samples=len(test), metric_max_abs=float(err),
                crossing_error_M=dt, end_error_M=dt_end, orthonormality_max=defect,
                crossing_frame_24fps=cross, horizon_radius_M=h,
                crossing_proper_s=frames[cross]["proper_time_s"])


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
