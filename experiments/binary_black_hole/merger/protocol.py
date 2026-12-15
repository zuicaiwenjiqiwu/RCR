"""E19 Round 1: freeze the benchmark and verify the parameter-scan protocol."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import platform

import numpy as np
import scipy

from engines.binary_black_hole.merger.transition import (
    BASELINE_COMMIT, BASELINE_SAMPLE_SHA256, Transition, TransitionCandidate,
    Window, frozen_v1,
)
from engines.binary_black_hole.physics.orbit import Orbit
from experiments.binary_black_hole.causal.curvature import fields

DEFAULT_SAMPLE = Path("engines/binary_black_hole/examples/gw150914.npz")
TIMES = (875., 890., 895., 898., 900., 910.)
HALF_WIDTHS = (.02, .01, .005)


def treatments(orbit):
    specs = {"adm-v1": None, "quintic-control": Transition()}
    for name, start, shape in (("early", -12., "quintic"), ("late", -4., "quintic"),
                               ("septic", -8., "septic"), ("bump", -8., "bump")):
        w = Window(start, 3., shape)
        specs[name] = Transition(w, w, w, w)
    geometry = Window(-12., 3., "septic")
    spin = Window(-8., 1., "septic")
    mass = Window(-8., 3., "septic")
    specs["staggered"] = Transition(mass, spin, geometry, geometry)
    specs["staggered-kinematic"] = Transition(mass, spin, geometry, geometry, "center_derivative")
    for name, spec in specs.items():
        yield name, spec, (frozen_v1(orbit) if spec is None else
                           TransitionCandidate(orbit, "adm", transition=spec))


def summarize(values):
    if not len(values):
        return None
    absval = np.abs(values[:, :3])
    return {"n": len(values), "p95_abs_H_M_R": np.percentile(absval, 95, axis=0).tolist(),
            "max_abs_H_M_R": absval.max(axis=0).tolist()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--sample", type=Path, default=DEFAULT_SAMPLE)
    p.add_argument("--n", type=int, default=9, help="Resolution of each off-equator slice")
    args = p.parse_args()
    if args.n < 3:
        p.error("--n must be at least 3")
    digest = sha256(args.sample.read_bytes()).hexdigest()
    if digest != BASELINE_SAMPLE_SHA256:
        p.error("E19 frozen comparison requires the exact baseline sample")
    orbit = Orbit(args.sample)
    axis = np.linspace(-4, 4, args.n)
    z = np.array([.25, .5, 1.])
    points = np.stack(np.meshgrid(axis, axis, z, indexing="ij"), axis=-1).reshape(-1, 3)
    specs = list(treatments(orbit))
    result = np.full((len(specs), len(TIMES), len(HALF_WIDTHS), len(points), 4), np.nan)
    valid = np.zeros(result.shape[:-1], dtype=bool)
    errors = {}
    for k, (name, _, candidate) in enumerate(specs):
        for j, t in enumerate(TIMES):
            for i, h in enumerate(HALF_WIDTHS):
                try:
                    ok, values = fields(candidate, t, points, h)
                except ValueError as exc:
                    # Invalid treatments remain visible, not silently optimized away.
                    errors[f"{name}/{t}/{h}"] = str(exc)
                    continue
                valid[k,j,i] = ok
                result[k,j,i,ok] = values[ok]
    common = valid.all(axis=(0, 2))
    report = {"schema":"rcr.bbh.e19-round1/1", "baseline_git":BASELINE_COMMIT,
              "sample_sha256":digest, "common_time_M":float(orbit.common),
              "times_M":TIMES, "half_widths_M":HALF_WIDTHS, "points_per_time":len(points),
              "unit_convention":"G=c=M=1; coordinate-time snapshots; off-equator diagnostic slices",
              "columns":["Hamiltonian","momentum_norm","Ricci_scalar","positive_x_null_speed"],
              "environment":{"python":platform.python_version(),"numpy":np.__version__,
                             "scipy":scipy.__version__}, "treatment_errors":errors,
              "common_all_treatments_all_steps_counts":common.sum(axis=1).tolist(),
              "treatments":{}}
    for k, (name, spec, _) in enumerate(specs):
        rows = []
        for j, t in enumerate(TIMES):
            mask = common[j]
            diff = np.abs(np.diff(result[k,j][:,mask,:3],axis=0))
            rows.append({"time_M":t, "valid_by_step":valid[k,j].sum(axis=1).tolist(),
                         "finest_native":summarize(result[k,j,-1,valid[k,j,-1]]),
                         "finest_common":summarize(result[k,j,-1,mask]),
                         "step_difference_p95":np.percentile(diff,95,axis=1).tolist()
                         if mask.any() else None})
        report["treatments"][name]={"parameters":asdict(spec) if spec else
                                    {"model":"adm","start":-8.,"end":3.,"shape":"quintic",
                                     "boost_rule":"independent"}, "records":rows}
    compare = valid[0] & valid[1]
    report["frozen_control_max_abs_difference"] = (
        float(np.max(np.abs(result[0][compare]-result[1][compare]))) if compare.any() else None)
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output/"slices.npz", points=points, valid=valid,
                        common=common, values=result, time=np.array(TIMES),
                        h=np.array(HALF_WIDTHS), labels=np.array([x[0] for x in specs]))
    (args.output/"protocol.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n",
                                          encoding="utf-8")


if __name__ == "__main__":
    main()
