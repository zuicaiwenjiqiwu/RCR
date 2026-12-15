"""Sample E27 boost and center kinematics without changing the frozen metric."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from engines.binary_black_hole.merger.transition import BASELINE_SAMPLE_SHA256, Transition, Window
from ..merger.residual_scan import DEFAULT_SAMPLE, Orbit, configurations

NAME_MAP = ("adm-v1", "early", "staggered", "staggered-kinematic")
CHANNELS = ("mass", "spin", "center", "boost")


def geometry(orbit, trace, time):
    """Return centers, their coordinate derivatives, and imposed KS boosts."""
    dt = time-orbit.common
    if dt >= trace.end:
        return (np.zeros((2, 3)),)*3
    body = orbit.bodies(time)
    c = np.stack([b[2] for b in body])
    v = np.stack([b[3] for b in body])
    wc, dwc, _ = trace.center.evaluate(dt)
    wv = trace.boost.evaluate(dt)[0]
    dc = (1.-wc)*v - dwc*c
    return (1.-wc)*c, dc, (dc if trace.boost_rule == "center_derivative" else (1.-wv)*v)


def summarize(orbit, trace, offsets, h):
    times = orbit.common+offsets
    expected = [geometry(orbit, trace, t) for t in times]
    dc = np.array([row[1] for row in expected])
    boost = np.array([row[2] for row in expected])
    ds = np.array([(geometry(orbit, trace, t+h)[0]-geometry(orbit, trace, t-h)[0])/(2*h)
                   for t in times])
    a = np.linalg.norm(boost, axis=-1)
    b = np.linalg.norm(boost-dc, axis=-1)
    return {"sampled_max_boost_c": float(a.max()), "max_boost_at_offset_M": float(offsets[a.argmax()//2]),
            "sampled_max_boost_minus_center_derivative_c": float(b.max()),
            "max_difference_at_offset_M": float(offsets[b.argmax()//2]),
            "center_derivative_fd_max_vector_error": float(np.linalg.norm(ds-dc, axis=-1).max()),
            "sampled_all_boosts_subluminal": bool(np.all(a<1.))}


def run(sample, points=2001, h=1.e-4):
    if points < 3 or not np.isfinite(h) or h <= 0:
        raise ValueError("Need at least three time samples and positive finite h")
    digest = sha256(sample.read_bytes()).hexdigest()
    if digest != BASELINE_SAMPLE_SHA256:
        raise ValueError("The round-3 audit requires the same ET sample as E19")
    orbit = Orbit(sample)
    records = {}
    offsets = np.linspace(-17., 4., points)
    for name, spec, _ in configurations(orbit):
        if name not in NAME_MAP:
            continue
        data = spec["transition"]
        trace = Transition(**{k: Window(**data[k]) for k in CHANNELS}, boost_rule=data["boost_rule"])
        records[name] = {**summarize(orbit, trace, offsets, h), "configuration": data}
    return {"schema":"rcr.bbh.e27-kinematics-audit/1", "sample_sha256":digest,
            "common_et_coordinate_time_M":float(orbit.common), "number_of_uniform_times":points,
            "offset_range_M":[float(offsets[0]),float(offsets[-1])], "center_fd_half_step_M":h,
            "records":records,
            "limits":"A sampled coordinate consistency check, not causality, field equations, "
                     "or proof of a valid dynamical spacetime."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sample", default=DEFAULT_SAMPLE, type=Path)
    a = parser.parse_args()
    result = run(a.sample)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
