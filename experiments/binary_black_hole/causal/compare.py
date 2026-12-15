"""Fixed-coordinate FP64 comparison of the three candidate metrics."""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import scipy

from engines.binary_black_hole.physics.candidates import Candidate
from engines.binary_black_hole.physics.orbit import Orbit
from .curvature import fields

SAMPLE = Path(__file__).resolve().parents[3]/"engines/binary_black_hole/examples/gw150914.npz"
TIMES = (450, 800, 875, 890, 895, 900, 903)
MODELS = ("sks", "adm", "hybrid")


def scan(o):
    rows = []
    for n in (24, 36, 48):
        axis = (np.arange(n)+.5)*12/n-6
        p = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
        for t in (0, *TIMES, 893, 898, 950):
            q = Candidate(o).q(t, p)
            for name in MODELS:
                g = Candidate(o, name).raw(t, p)
                det = np.linalg.det(g)
                if not np.isfinite(det).all():
                    raise ArithmeticError("nonfinite determinant")
                rows.append(dict(n=n, t=t, model=name, invalid=int((det >= 0).sum()),
                                 max_det=det.max(), max_q=q.max(),
                                 det_identity_error=float(abs(det+1-q).max()) if name=="sks" else None))
    return rows


def summaries(values):
    if not len(values):
        return None
    return dict(count=len(values), median=np.median(abs(values), axis=0).tolist(),
                p95=np.percentile(abs(values), 95, axis=0).tolist(),
                peak=np.max(abs(values), axis=0).tolist())


def constraints(o):
    # Equal coordinate volume, shared masks. Keep high-Q shells separate.
    axis = (np.arange(12)+.5)*.5-3
    p = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    rows = []
    for t in TIMES:
        q = Candidate(o).q(t, p)
        for h in (.04, .02, .01):
            results = [fields(Candidate(o, name), t, p, h) for name in MODELS]
            common = np.logical_and.reduce([r[0] for r in results])
            for name, (valid, data) in zip(MODELS, results):
                rows.append(dict(t=t, h=h, model=name, excluded=int((~valid).sum()),
                                 common=summaries(data[common]),
                                 band=summaries(data[common & (q>.3) & (q<.8)]),
                                 repaired=summaries(data[valid & (q>=1)])))
    return rows


def sensitivity(o):
    x = np.linspace(-4., 4., 161)
    p = np.column_stack([x, np.zeros(len(x)), np.full(len(x), .5)])
    rows = []
    for t in (875, 890, 895, 898):
        for low, high, start in ((.3,.8,-8), (.1,.6,-8), (.5,.95,-8),
                                 (.3,.8,-12), (.3,.8,-4)):
            c = Candidate(o, "hybrid", low, high, start)
            ok, data = fields(c, t, p, .01)
            rows.append(dict(t=t, low=low, high=high, start=start, stats=summaries(data[ok]),
                             min_speed=data[ok, 3].min(), max_speed=data[ok, 3].max()))
    return rows


def continuity(o):
    p = np.array([[0., 0., .5], [2., 0., .5], [4., 0., 1.]])
    rows = []
    for name in MODELS:
        c = Candidate(o, name)
        for t in (o.common-8, o.common+3):
            for dt in (.1, .05, .025):
                a, left = fields(c, t-dt, p, dt/5)
                b, right = fields(c, t+dt, p, dt/5)
                rows.append(dict(model=name, t=t, dt=dt, valid=(a&b).tolist(),
                                 delta=summaries(right[a&b]-left[a&b])))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("tasks", nargs="+", choices=("limits", "scan", "constraints",
                                                      "sensitivity", "continuity", "rays", "nr"))
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    o = Orbit(SAMPLE)
    meta = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                system=platform.platform(), precision="CPU FP64", tasks=args.tasks,
                sample_sha256=hashlib.sha256(SAMPLE.read_bytes()).hexdigest())
    (args.output/"environment.json").write_text(json.dumps(meta, indent=2))
    for task in args.tasks:
        if task == "limits":
            from .limits import run
            result = run()
        elif task == "rays":
            from .rays import run
            result = run(o, args.output)
        elif task == "nr":
            from .nr import run
            result = run(o, args.archive)
        else:
            result = dict(scan=scan, constraints=constraints, sensitivity=sensitivity,
                          continuity=continuity)[task](o)
        (args.output/(task+".json")).write_text(json.dumps(result, indent=2, allow_nan=False))
        print(task, "done", flush=True)


if __name__ == "__main__":
    main()
