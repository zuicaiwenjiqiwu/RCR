"""Pack E28 path metrics and E24 end states without filling unsampled pixels."""
import argparse
import json
from pathlib import Path

import numpy as np

from ..round3_optics.long_trace import Reason

METRICS = ("ricci_l1","weyl_l1","eta_optical","j_ricci","j_weyl",
           "squared_integral_ratio","jacobi_det","endpoint_difference_M")


def pack(report, data):
    models = list(data)
    uv = data[models[0]]["uv"]
    if not all(np.array_equal(d["uv"],uv) for d in data.values()):
        raise ValueError("Maps use different direction grids")
    shape=(len(models),)+uv.shape[:-1]
    arrays={k:np.full(shape,np.nan) for k in METRICS}
    arrays["optical_sampled"]=np.zeros(shape,dtype=bool)
    arrays["terminal_reason"]=np.stack([data[m]["reason"][-1,-1] for m in models])
    arrays["eulerian_observer_to_emitter_frequency_ratio"]=np.where(
        arrays["terminal_reason"]==Reason.SPHERE, np.stack([data[m]["frequency"] for m in models]),np.nan)
    arrays["uv"]=uv
    arrays["models"]=np.asarray(models)
    arrays["terminal_reason_names"]=np.array([v.name for v in Reason])
    ok={tuple(x) for x in report["common_accepted"]}
    for row in report["rows"]:
        idx=tuple(row["index"])
        if row["model"] not in models or idx not in ok or row["stencil"]!=.006:
            continue
        i=(models.index(row["model"]),)+idx
        if arrays["optical_sampled"][i] or arrays["terminal_reason"][i]!=Reason.SPHERE:
            raise ValueError("Duplicate or uncorrelated beam")
        if row["status"]!="finite_sphere" or row["endpoint_difference_M"]>=.005:
            raise ValueError("Beam failed the shared support gate")
        arrays["optical_sampled"][i]=True
        for k in METRICS:
            if row[k] is not None:
                arrays[k][i]=row[k]
    if not np.all(arrays["optical_sampled"].sum(axis=tuple(range(1,len(shape))))==len(ok)):
        raise ValueError("Missing optical records on common support")
    return arrays


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data_dir",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    report=json.loads((a.data_dir/"beams.json").read_text())
    data={}
    for m in ("frozen","wide","staggered-kinematic"):
        with np.load(a.data_dir/f"budget_{m}.npz",allow_pickle=False) as f:
            data[m]=dict(f)
    arrays=pack(report,data)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("xb") as f:
        np.savez_compressed(f,**arrays)


if __name__=="__main__":
    main()
