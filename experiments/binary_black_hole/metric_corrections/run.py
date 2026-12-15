"""E31 grid calibration and held-out V1/V2 geometry checks. See README.md."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import platform
import time

import numpy as np
import scipy

from engines.binary_black_hole.physics.orbit import Orbit
from engines.binary_black_hole.merger.transition import BASELINE_SAMPLE_SHA256, frozen_v1
from ..horizons.run import SAMPLE
from ..merger.protocol import treatments
from ..merger.residual_scan import compare, grid, COLUMNS, STEPS
from ..residuals.diagnostics import diagnostics
from .model import CorrectedADM, Correction

TRAIN = (893., 896., 899.)
HOLDOUT = (895., 898., 900.)
BOXES = {"core": 1.5, "bulk": 3.}
AMPLITUDES = (-.2, .2)


def calibrate(orbit):
    """Fixed finite challengers, no post-selection on held-out samples."""
    candidates = {"adm-v1": frozen_v1(orbit)}
    for a in AMPLITUDES:
        for family, b, c in (("A", 0., 0.),
                             *(("B", v, 0.) for v in AMPLITUDES),
                             *(("C", 0., v) for v in AMPLITUDES)):
            name = f"V2-{family}/{a:+.1f},{b:+.1f},{c:+.1f}"
            candidates[name] = CorrectedADM(orbit, correction=Correction(a, b, c))
    ratios = []
    cells = []
    for t in TRAIN:
        for label, radius in BOXES.items():
            points = grid(radius, 8)
            results = [diagnostics(model, t, points, .01) for model in candidates.values()]
            ok = np.logical_and.reduce([d["flags"] == 0 for d in results])
            if not ok.all():
                raise ValueError("Calibration requires complete shared domain")
            p = np.array([np.percentile(np.column_stack((abs(d["H"][ok]),
                          d["momentum_norm"][ok], d["epsilon_R"][ok])), [95, 99], axis=0)
                          for d in results])
            if not np.isfinite(p).all() or np.min(p[0]) <= 0:
                raise ValueError("Degenerate calibration denominator")
            ratios.append(p/p[0])
            cells.append(dict(t=t, box=label, count=int(ok.sum())))
    scores = np.mean(ratios, axis=(0, 2, 3))
    by_name = dict(zip(candidates, scores.tolist()))
    selected = {family: min((k for k in candidates if k.startswith(family)), key=by_name.get)
                for family in ("V2-A", "V2-B", "V2-C")}
    early = next(m for name, _, m in treatments(orbit) if name == "early")
    models = {"adm-v1": candidates["adm-v1"], "early": early,
              **{k: candidates[v] for k, v in selected.items()}}
    return models, dict(cells=cells, scores=by_name, selected=selected,
                        coefficients={k: asdict(models[k].correction) for k in selected})


def validate(models, t, radius, n):
    """Reuse E19's full 4D Ricci derivatives and common-mask refinement."""
    points = grid(radius, n)
    row, raw = compare(t, points, [(k, None, m) for k, m in models.items()])
    mask = raw["common"]
    for i, result in enumerate(row["models"].values()):
        paired = abs(raw["values"][i, -1, mask])-abs(raw["values"][0, -1, mask])
        result["paired_worse_count"] = (paired > 0).sum(axis=0).tolist()
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--skip-tubes", action="store_true")
    args = parser.parse_args()
    digest = sha256(SAMPLE.read_bytes()).hexdigest()
    if digest != BASELINE_SAMPLE_SHA256:
        parser.error("E31 requires frozen GW150914 input")
    args.output.mkdir(parents=True, exist_ok=False)
    orbit = Orbit(SAMPLE)
    start = time.monotonic()
    models, calibration = calibrate(orbit)
    print(calibration, flush=True)
    result = dict(schema="rcr.bbh.e31/1", sample_sha256=digest, tc=float(orbit.common),
                  environment=dict(python=platform.python_version(), numpy=np.__version__,
                                   scipy=scipy.__version__, cpu=platform.machine(), precision="FP64"),
                  calibration=calibration, columns=COLUMNS, steps=STEPS, volumes=[], tubes=[])
    for t in HOLDOUT:
        for box, radius in BOXES.items():
            for n in (8, 12):
                row = validate(models, t, radius, n)
                row.update(n=n, box=box)
                result["volumes"].append(row)
                print(t, box, n, [round(v["common"]["p99"][-1], 5)
                                   for v in row["models"].values()], flush=True)
    if not args.skip_tubes:
        from .tube import check_tube
        for t in HOLDOUT:
            for name, model in models.items():
                row = check_tube(model, t)
                print(t, name, row, flush=True)
                result["tubes"].append(dict(t=t, model=name, **row))
    result["elapsed_s"] = time.monotonic()-start
    (args.output/"e31.json").write_text(json.dumps(result, indent=2, allow_nan=False)
                                        +"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
