"""E16/E17 merger-window diagnostics, not physical capture labels."""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import scipy

from engines.binary_black_hole.physics.candidates import Candidate
from .run import H, Orbit, SAMPLE
from .spectral import harmonics, measure, solve
from .topology import trace

MODELS = {"adm_frozen": (-8.,3.), "adm_wide": (-12.,3.)}
TIMES = (875., 890., 893., 895., 898., 900., 902., 905.)
RESIDUAL_TOL = 1.e-5  # numerical root screen, not a model accuracy threshold


def signed_level(surface, points):
    """Surface membership diagnostic only. Positive means outside fitted MOTS.

    The axis is evaluated using a tiny angular offset; the origin and
    unavailable candidate evidence raise an error.
    """
    if surface["status"] != "low_residual_candidate":
        raise ValueError("candidate surface unavailable")
    p = np.asarray(points, dtype=float)-surface["center"]
    shape = p.shape[:-1]
    p = p.reshape(-1,3)
    radius = np.linalg.norm(p, axis=1)
    if np.any(radius == 0) or not np.isfinite(radius).all():
        raise ValueError("undefined direction")
    z = np.clip(p[:,2]/radius, -1+1e-15, 1-1e-15)
    phi = np.arctan2(p[:,1],p[:,0])
    return (radius-harmonics(surface["L"], z, phi)[0]@surface["coefficients"]).reshape(shape)


def common_surfaces(metric, orbit, times=TIMES, degrees=(4,8,12)):
    """Go from stationary Kerr to earlier slices; do not bridge a failed fit."""
    center = np.zeros(3)
    seed = orbit.mf*(1+np.sqrt(1-orbit.chi**2))
    previous = None
    result = []
    for t in sorted(times, reverse=True):
        current = previous if previous is not None else seed
        runs = []
        row = dict(t=t, center=center.tolist(), capture_validated=False, status="unresolved",
                   stability="not_checked", outermost="not_checked",
                   residual_tolerance=RESIDUAL_TOL)
        try:
            for degree in degrees:
                current = current[:(degree+1)**2] if not np.isscalar(current) else current
                fit = solve(metric, t, center, current, degree, iterations=15)
                current = fit["coefficients"]
                fine = measure(metric, t, center, degree, current, 2*(degree+5)+5, H/2)
                runs.append(dict(fit=fit, refined=fine))
            converged = max(fit["validation"]["peak"], fine["peak"]) < RESIDUAL_TOL
            if converged:
                row["status"] = "low_residual_candidate"
                row.update(L=degree, coefficients=current)
            previous = current if converged else None
            row.update(validation=fine, issue=None if converged else "residual_screen_failed")
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            previous = None
            row.update(validation=None, issue=str(exc))
        row["order_scan"] = runs
        result.append(row)
    return sorted(result,key=lambda r:r["t"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("output/bbh-dynamic-horizons"))
    p.add_argument("--quick", action="store_true")
    p.add_argument("--stop", type=float, default=875.)
    args = p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    orbit = Orbit(SAMPLE)
    rows = dict(surfaces=[], generators=[], schema="bbh-horizon-evidence-1",
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                common=orbit.common, mass=orbit.mf, chi=orbit.chi,
                sample_sha256=hashlib.sha256(SAMPLE.read_bytes()).hexdigest())

    def save():
        (args.output/"report.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")
    for model, (start,end) in MODELS.items():
        metric = Candidate(orbit,"adm",start=start,end=end).metric
        for row in common_surfaces(metric, orbit):
            row.update(model=model,window_offsets=[start,end])
            rows["surfaces"].append(row)
            print(model, row["t"], row["status"],
                  None if row["validation"] is None else row["validation"]["peak"], flush=True)
        save()
        settings = [(64,1.,1.)] if args.quick else [
            (256, .5, .99), (256, .5, 1.), (256, .5, 1.01),
            (512, .25, 1.), (512, .5, 1.), (256, .25, 1.)]
        for count, dt, scale in settings:
            summary, mesh = trace(metric,orbit,count,dt,scale,args.stop)
            path = f"{model}-n{count}-dt{dt}-scale{scale}.npz"
            np.savez_compressed(args.output/path,**mesh)
            summary.update(model=model,window_offsets=[start,end],mesh=path)
            rows["generators"].append(summary)
            print(model, count, dt, scale, summary["integration_status"],
                  summary["summaries"][-1], flush=True)
            save()


if __name__ == "__main__":
    main()
