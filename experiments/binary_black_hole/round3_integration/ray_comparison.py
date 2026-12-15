"""Cross-check E24 continuation and E27 optical differences on one shared mask."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from ..round3_optics.long_trace import Reason

MODELS = ("frozen", "frozen-fine", "wide", "staggered-kinematic")


def validate(d):
    why, dt = d["reason"], d["elapsed"]
    if why.shape != dt.shape or why.shape[:2] != (len(d["budgets"]), len(d["caps"])):
        raise ValueError("Malformed reason/elapsed arrays")
    if not np.isin(why, [r.value for r in Reason]).all():
        raise ValueError("Unknown reason")
    terminal = why[:-1] != Reason.BUDGET
    if np.any((why[:-1] != why[1:]) & terminal) or np.any((dt[:-1] != dt[1:]) & terminal):
        raise ValueError("A terminated trajectory changed reason or time with the budget")
    escaped = why == Reason.SPHERE
    if np.any(escaped[:, :-1] & ~escaped[:, 1:]):
        raise ValueError("Lifting the counterfactual guard revoked a sphere crossing")
    if np.any(~np.isfinite(dt)) or np.any(dt < 0):
        raise ValueError("Invalid elapsed time")
    limits = d["budgets"].reshape((len(d["budgets"]),)+(1,)*(dt.ndim-1))
    if np.any(dt > limits):
        raise ValueError("An elapsed time exceeded its budget")
    return d


def comparison(data):
    base = data["frozen"]
    for d in data.values():
        validate(d)
        for key in ("uv", "caps", "budgets"):
            if not np.array_equal(base[key],d[key]):
                raise ValueError("Budget, guard or camera directions do not match")
    shared = np.logical_and.reduce([a["reason"][-1,-1]==Reason.SPHERE for a in data.values()])
    n = int(np.count_nonzero(shared))
    result = {"shared_all_model_sphere_count":n, "parameters":{"budget_M":float(base["budgets"][-1]),
              "covector_guard":float(base["caps"][-1])}, "models":{}}
    prev = base["reason"][-1,-1]
    for model, d in data.items():
        a = d["reason"][-1,-1]
        result["models"][model] = {"terminal_class_changes_vs_frozen": int(np.count_nonzero(a!=prev)),
            "shared_xyz_component_rms_M":float(np.sqrt(np.mean((d["terminal_xyz"][shared]-
                                                base["terminal_xyz"][shared])**2))) if n else None,
            "shared_frequency_ratio_rms":float(np.sqrt(np.mean((d["frequency"][shared]-
                                            base["frequency"][shared])**2))) if n else None}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data_dir",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    data={}
    hashes={}
    for name in MODELS:
        f=a.data_dir/f"budget_{name}.npz"
        hashes[name]=sha256(f.read_bytes()).hexdigest()
        with np.load(f,allow_pickle=False) as npz:
            data[name]=dict(npz)
    result=comparison(data)
    result["input_sha256"]=hashes
    result["caution"]="Finite background only; same observable sample, not model accuracy vs NR."
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
