"""E19 curvature and constraint comparison on paired coordinate samples."""
import argparse
import csv
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import platform
import time

import numpy as np
import scipy

from engines.binary_black_hole.merger.transition import (
    BASELINE_COMMIT, BASELINE_SAMPLE_SHA256, Transition, TransitionCandidate, Window,
)
from engines.binary_black_hole.physics.candidates import Candidate
from engines.binary_black_hole.physics.orbit import Orbit
from ..residuals.diagnostics import diagnostics
from .protocol import DEFAULT_SAMPLE, treatments

STEPS = (.02, .01, .005)
COLUMNS = ("H", "momentum_norm", "abs_R4", "epsilon_R")
REFINEMENT_TIMES = (890., 893., 895., 896., 898., 900., 910.)


def configurations(orbit):
    yield "sks", {"model": "sks", "transition": asdict(Transition())}, Candidate(orbit, "sks")
    for name, tr, candidate in treatments(orbit):
        if name != "quintic-control":  # tested equivalent to frozen V1 in the R1 protocol
            yield name, {"model": "adm", "transition": asdict(tr or Transition())}, candidate
    w = Window(-16., 3.)
    tr = Transition(w, w, w, w)
    yield "wide", {"model": "adm", "transition": asdict(tr)}, TransitionCandidate(
        orbit, "adm", transition=tr)


def event_times(orbit, configs):
    offsets = {params["transition"][channel][key] for _, params, _ in configs
               for channel in ("mass", "spin", "center", "boost") for key in ("start", "end")}
    return np.unique([875., *range(888, 904), 910., orbit.common,
                      *(orbit.common+s for s in offsets)])


def grid(half_extent, n):
    axis = half_extent*((np.arange(n)+.5)*2/n-1)
    return np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)


def summarize(x):
    if not len(x):
        return None
    p95, p99 = np.percentile(abs(x), [95, 99], axis=0)
    return {"count": len(x), "p95": p95.tolist(), "p99": p99.tolist(),
            "peak": abs(x).max(axis=0).tolist()}


def compare(t, points, configs, steps=STEPS):
    reports, residuals, masks, deltas, errors = {}, {}, {}, {}, {}
    for name, _, candidate in configs:
        vals, tensors, flags = [], [], []
        for h in steps:
            try:
                d = diagnostics(candidate, t, points, h)
            except ValueError as exc:
                # Candidate constructor/trajectory failures are recorded at cell level,
                # not treated as vacuum or mixed into point-level disk/signature bits.
                if not str(exc).startswith(("Invalid Kerr parameters or boost", "Outside model domain",
                                            "Outside binary interval")):
                    raise
                errors[f"{name}/{h}"] = str(exc)
                flags.append(np.full(len(points), 16, dtype=np.uint8))
                vals.append(np.full((len(points), len(COLUMNS)), np.nan))
                tensors.append(np.full((len(points), 4, 4), np.nan))
                continue
            flags.append(d["flags"])
            vals.append(np.column_stack((d["H"], d["momentum_norm"], abs(d["R4"]), d["epsilon_R"])))
            tensors.append(d["Ricci"])
        residuals[name], masks[name] = np.array(vals), np.array(flags)
        deltas[name] = np.linalg.norm(np.diff(tensors, axis=0), axis=(-1, -2))

    common = np.logical_and.reduce([np.all(mask == 0, axis=0) for mask in masks.values()])
    controls = (masks["adm-v1"] == 0).all(axis=0)
    for name, values in residuals.items():
        ok = masks[name] == 0
        pair = controls & ok.all(axis=0)
        near_limit = deltas[name][-1]
        report = {"valid_counts": ok.sum(axis=1).tolist(),
                  "common": summarize(values[-1, common]),
                  "native": summarize(values[-1, ok[-1]]),
                  "pair_vs_v1": summarize(values[-1, pair]),
                  "v1_on_pair": summarize(residuals["adm-v1"][-1, pair]),
                  "common_peak_point": (points[common][values[-1, common, -1].argmax()].tolist()
                                        if common.any() else None),
                  "native_peak_step_delta": (float(near_limit[ok.all(axis=0)].max())
                                             if ok.all(axis=0).any() else None),
                  "step_p95_tensor_delta": (np.percentile(deltas[name][:, common], 95, axis=1).tolist()
                                            if common.any() else None)}
        report["step_p95_order"] = (float(np.log2(np.divide(*report["step_p95_tensor_delta"])))
                                     if (len(steps) == 3 and report["step_p95_tensor_delta"]
                                         and min(report["step_p95_tensor_delta"]) > 0) else None)
        reports[name] = report
    raw = {"points": points, "labels": np.array(list(masks)),
           "time_M": np.array(t), "steps_M": np.array(steps), "columns": np.array(COLUMNS),
           "flags": np.array(list(masks.values())), "values": np.array(list(residuals.values())),
           "step_tensor_delta": np.array(list(deltas.values())), "common": common}
    return dict(time_M=float(t), common_count=int(common.sum()), models=reports,
                evaluation_errors=errors), raw


def write_table(result, path):
    identity = ["n_axis", "time_M", "domain", "model", "valid_h020",
                "valid_h010", "valid_h005", "common_count", "pair_vs_v1_count",
                "step_p95_tensor_delta_h020_h010", "step_p95_tensor_delta_h010_h005",
                "step_p95_order"]
    definitions = [(support, statistic, col)
                   for support in ("common", "native")
                   for statistic in ("p95", "p99", "peak") for col in COLUMNS]
    columns = identity + ["_".join(x) for x in definitions]
    with path.open("w", newline="", encoding="utf-8") as f:
        table = csv.writer(f, lineterminator="\n")
        table.writerow(columns)
        for row in result["snapshots"]:
            for label, m in row["models"].items():
                table.writerow([result["n_axis"], row["time_M"], row["domain"], label,
                                *m["valid_counts"], row["common_count"],
                                (m["pair_vs_v1"] or {"count": 0})["count"],
                                *(m["step_p95_tensor_delta"] or [None, None]), m["step_p95_order"],
                                *((m[s][stat][COLUMNS.index(c)] if m[s] else None)
                                  for s, stat, c in definitions)])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--sample", type=Path, default=DEFAULT_SAMPLE)
    p.add_argument("--n", type=int, default=12, help="Even points per axis for both bulk and core")
    p.add_argument("--times", type=float, nargs="+", help="Explicit times in M; default includes all breakpoints")
    p.add_argument("--raw", action="store_true", help="Keep per-time NPZ arrays for independent horizon masks")
    a = p.parse_args()
    if a.n % 2 or not 4 <= a.n <= 32:
        p.error("--n must be even and in [4,32]")
    if a.times is not None and (not np.isfinite(a.times).all() or len(set(a.times)) != len(a.times)):
        p.error("--times must be finite and unique")
    digest = sha256(a.sample.read_bytes()).hexdigest()
    if digest != BASELINE_SAMPLE_SHA256:
        p.error("E19 frozen comparison requires exact baseline sample")
    orbit = Orbit(a.sample)
    configs = list(configurations(orbit))
    times = list(event_times(orbit, configs)) if a.times is None else sorted(a.times)
    grids = {"bulk": grid(3., a.n), "core": grid(1.5, a.n)}
    a.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    result = {"schema": "rcr.bbh.e19-residual-scan/1", "frozen_baseline_git": BASELINE_COMMIT,
              "sample_sha256": digest, "common_time_M": float(orbit.common),
              "n_axis": a.n, "domain_half_extent_M": {"bulk": 3., "core": 1.5},
              "columns": COLUMNS, "half_widths_M": STEPS,
              "parameters": {k: v for k, v, _ in configs},
              "environment": {"python": platform.python_version(), "numpy": np.__version__,
                              "scipy": scipy.__version__, "platform": platform.platform()},
              "snapshots": []}
    for idx, t in enumerate(times):
        for name, points in grids.items():
            row, raw = compare(t, points, configs)
            row["domain"] = name
            if a.raw:
                filename = f"{name}_{idx:03d}.npz"
                np.savez_compressed(a.output/filename, **raw)
                row["raw"] = filename
            result["snapshots"].append(row)
        print(f"t={t:.9f}M complete", flush=True)
    result["compute_and_save_s"] = time.monotonic()-start
    write_table(result, a.output/"comparison.csv")
    (a.output/"residual-scan.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n",
                                               encoding="utf-8")


if __name__ == "__main__":
    main()
