"""E31: trace only the E25 local branch, without inferring outermost status."""
import json
from pathlib import Path

import numpy as np

from ..horizons.mots_branches import bounded, SCREEN, surface_study
from ..horizons.run import H, expansion
from ..horizons.spectral import solve, measure, grid, harmonics, frame, geometry


def _seed(t):
    path = Path(__file__).resolve().parents[1]/"horizons/results/e25-branches.json"
    rows = json.loads(path.read_text(encoding="utf-8"))["surfaces"]
    roots = next(r["roots"] for r in rows if r["t"] == t and r["model"] == "adm-v1")
    if len(roots) != 1:
        raise ValueError("Expected unique archived seed at this time")
    return np.array(roots[0]["coefficients"])


def _fit(model, t, seed):
    center = np.zeros(3)
    fit = solve(model.metric, t, center, seed, 12, iterations=12)
    c = np.array(fit["coefficients"])
    check = measure(model.metric, t, center, 12, c, 39, H/2)
    peak = max(fit["validation"]["peak"], check["peak"])
    if not bounded(fit) or not bounded({"validation": check}) or not peak < SCREEN:
        raise ValueError(f"Failed finite candidate screen at t={t}; peak={peak:.6g}")
    return c, check["area"], peak


def check_tube(model, t):
    result = {"root_screen": False, "tube_screen": False, "derivatives": []}
    try:
        c, area, peak = _fit(model, t, _seed(t))
        result.update(root_screen=True, area=area, peak=peak)
        # Same stress and stability screen as E25, on each model's own surface.
        root = {"center": [0.]*3, "coefficients": c}
        surface_study(model, t, root)
        result.update(stability=root["numeric_stability"],
                      eigenvalues=[s["eigenvalue"] for s in root["stability"]],
                      stress=root["null_effective_stress"])
        z, p, _ = grid(19, .625)
        y = harmonics(12, z, p)
        x, df, hess = geometry(np.zeros(3), frame(z, p), y@c)
        result["theta_in_max"] = float(expansion(model.metric, t, x, -df, -hess, H/2).max())
        inv = np.linalg.inv(model.metric(t, x))
        for dt in (.2, .1):
            left, right = [_fit(model, t+sign*dt, c) for sign in (-1, 1)]
            dr = y[0]@((right[0]-left[0])/(2*dt))
            normal = np.column_stack((-dr, df))
            norm = np.einsum("ni,nij,nj->n", normal, inv, normal)
            result["derivatives"].append(dict(
                dt=dt, darea_dt=(right[1]-left[1])/(2*dt),
                neighbor_peak=max(left[2], right[2]), normal_sq_min=float(norm.min()),
                normal_sq_max=float(norm.max()),
                max_radial_displacement=max(float(abs(y[0]@(a[0]-c)).max())
                                            for a in (left, right))))
        result["tube_screen"] = True
    except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
        result["reason"] = str(exc)
    return result
