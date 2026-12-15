"""Pair E19 residuals at coordinates outside both available E16 candidate MOTSs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from ..horizons.dynamic import signed_level
from ..merger.residual_scan import summarize

TREATMENTS = (("adm-v1", "adm_frozen", -8.), ("early", "adm_wide", -12.))
SHARED_TIMES = (895., 898., 900.)
CHANNELS = ("mass", "spin", "center", "boost")


def validate_alignment(curvature, horizons):
    if (curvature["sample_sha256"] != horizons["sample_sha256"]
            or not np.isclose(curvature["common_time_M"], horizons["common"], rtol=0, atol=1.e-11)):
        raise ValueError("E19 and E16 must use the same sample and time origin")
    for label, horizon, start in TREATMENTS:
        row = curvature["parameters"][label]
        tr = row["transition"]
        w = {"start": start, "end": 3., "shape": "quintic"}
        if row["model"] != "adm" or tr["boost_rule"] != "independent" or any(
                tr[key] != w for key in CHANNELS):
            raise ValueError("E19 window does not match E16")
        if not all(r["window_offsets"] == [start, 3.] for r in horizons["surfaces"]
                   if r["model"] == horizon):
            raise ValueError("Unexpected E16 window offsets")


def paired_summaries(points, flags, values, surfaces, margin):
    """The same points and individually valid stencils enter both measurements.

    The margin is a coordinate buffer on F, not proper distance or a validated
    safety boundary. No inference about the region's causal connectivity.
    """
    if (points.ndim != 2 or points.shape[1] != 3 or not len(points)
            or flags.ndim != 3 or flags.shape[0] != 2 or flags.shape[2] != len(points)
            or values.shape != flags.shape+(4,) or not np.isfinite(points).all()):
        raise ValueError("Inconsistent E19 raw arrays")
    common = np.all(flags == 0, axis=(0, 1))
    if not np.isfinite(values[:, :, common]).all():
        raise ValueError("Nonfinite residual on valid stencil")
    levels = np.array([signed_level(s, points) for s in surfaces])
    if not np.isfinite(levels).all():
        raise ValueError("Nonfinite candidate surface level")
    outside = np.all(levels > margin, axis=0)
    reports = {}
    for name, mask in (("all_common", common), ("outside_both_candidates", common & outside)):
        s0, s1 = (summarize(arr[-1, mask]) for arr in values)
        reports[name] = {"count": int(mask.sum()), "frozen": s0, "wide": s1,
                         "fraction_pointwise_abs_residual_decreased":
                         np.mean(abs(values[1,-1,mask]) < abs(values[0,-1,mask]),axis=0).tolist()
                         if mask.any() else None}
    return reports


def review(curvature_path, horizons_path, margin=.05):
    if not np.isfinite(margin) or margin < 0:
        raise ValueError("Expected a finite nonnegative margin")
    inputs = [path.read_bytes() for path in (curvature_path, horizons_path)]
    curvature, horizons = map(json.loads, inputs)
    validate_alignment(curvature, horizons)
    records = []
    for t in SHARED_TIMES:
        for domain in ("bulk", "core"):
            record = {"time_M": t, "domain": domain, "status": "unresolved"}
            records.append(record)
            fits = [[r for r in horizons["surfaces"] if r["model"] == target and
                     r["t"] == t and r["status"] == "low_residual_candidate"]
                    for _, target, _ in TREATMENTS]
            if any(len(s) != 1 for s in fits):
                record["issue"] = "both E16 candidate surfaces required at identical coordinate time"
                continue
            rows = [r for r in curvature["snapshots"] if r["time_M"] == t and r["domain"] == domain]
            if len(rows) != 1 or "raw" not in rows[0]:
                record["issue"] = "E19 point data absent; run residual_scan with --raw"
                continue
            raw_file = rows[0]["raw"]
            if Path(raw_file).name != raw_file:
                raise ValueError("E19 NPZ must be a sibling of its report")
            with np.load(curvature_path.parent / raw_file, allow_pickle=False) as raw:
                labels = raw["labels"].tolist()
                pair = [labels.index(label) for label, _, _ in TREATMENTS]
                if raw["time_M"].item() != t or raw["columns"].tolist() != curvature["columns"]:
                    raise ValueError("E19 raw points have inconsistent time or columns")
                records[-1].update(paired_summaries(raw["points"], raw["flags"][pair],
                                                  raw["values"][pair], [s[0] for s in fits], margin))
            record["status"] = ("candidate_geometry_comparison"
                                if record["outside_both_candidates"]["count"] else "no_shared_exterior_samples")
    return {"schema": "rcr.bbh.e16-e19-paired/1", "sample_sha256": curvature["sample_sha256"],
            "source_report_sha256": dict(zip(("E19", "E16"), [sha256(raw).hexdigest() for raw in inputs])),
            "columns": curvature["columns"], "coordinate_buffer_M": margin,
            "caution": "Not a physically validated exterior: candidate surfaces only; no capture labels.",
            "records": records}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("curvature", type=Path)
    p.add_argument("horizons", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--margin", type=float, default=.05)
    a = p.parse_args()
    results = review(a.curvature, a.horizons, a.margin)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x", encoding="utf-8") as f:
        json.dump(results, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
