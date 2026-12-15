"""Compare per-ray classifications and sky transport to the independent NumPy solver."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from . import trace_rays, equirectangular


def compare(require="fp64"):
    from engines.kerr_infall.physics import solve_worldline
    directions = equirectangular(20, 10)
    # Near the critical curve tiny errors get amplified; these are gates for
    # this reproducible finite probe, not a certification of every image pixel.
    limits = {"fp64": 1.e-8, "mixed": 2.e-4, "fp32": 2.e-3}
    cases = []
    for a in (0., .7):
        world = solve_worldline(spin=a)
        for name, t, options in (("exterior", 0., {}),
                                 ("before", world.tau_horizon-.001, {}),
                                 ("after", world.tau_horizon+.001, {}),
                                 ("interior", world.tau_end, {}),
                                 ("past_cutoff", world.tau_end, {"past_limit": .5}),
                                 ("exhausted", 0., {"max_steps": 1})):
            state = world.sample(t)
            start = perf_counter()
            ref = trace_rays(state, directions, **options)
            cpu_s = perf_counter()-start
            for precision, tol in limits.items():
                start = perf_counter()
                dev = trace_rays(state, directions, backend="opencl", precision=precision,
                                 tile_rays=79, **options)
                elapsed = perf_counter()-start
                mismatch = int(np.count_nonzero(ref["status"] != dev["status"]))
                d = float(np.max(np.linalg.norm(dev["direction"]-ref["direction"], axis=-1)))
                shift = float(np.max(np.abs(dev["shift"]-ref["shift"])))
                rms = float(np.sqrt(np.mean((dev["rgb"]-ref["rgb"])**2)))
                hist = np.bincount(dev["status"].ravel(), minlength=6).tolist()
                ok = (not mismatch and d < tol and shift < tol and not hist[5]
                      and (not hist[4] or name == "exhausted")
                      and rms < (1.e-6 if precision == "fp64" else .01))
                cases.append(dict(spin=a, case=name, **dev["opencl"], cpu_reference_s=cpu_s,
                                  opencl_wall_s=elapsed, class_counts=hist, mismatches=mismatch,
                                  max_direction_error=d, max_shift_error=shift, rgb_rmse=rms,
                                  max_steps=int(dev["steps"].max()),
                                  mean_steps=float(dev["steps"].mean()), passed=bool(ok)))
    coverage = np.sum([case["class_counts"] for case in cases], axis=0)
    passed_by_precision = {key: all(c["passed"] for c in cases if c["precision"] == key)
                           for key in limits}
    return dict(cases=cases, passed_by_precision=passed_by_precision, required_precision=require, tested_rays=len(cases)*directions.shape[0]*directions.shape[1],
                coverage=coverage.tolist(), direction_and_shift_limits=limits,
                passed=passed_by_precision[require] and bool(np.all(coverage[[0,2,3,4]])))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--require", choices=["fp64", "mixed", "fp32"], default="fp64")
    args = p.parse_args()
    result = compare(args.require)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print("OpenCL", result["cases"][0]["device_type"], result["cases"][0]["device"],
          "passed by precision:", result["passed_by_precision"], "rays:", result["tested_rays"])
    raise SystemExit(0 if result["passed"] else 1)
