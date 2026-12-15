"""Compare intersections on the finite background sphere; use common valid rays only."""
import json
from pathlib import Path
import sys
import numpy as np
from .compare import SAMPLE, Orbit, MODELS
from .rays import case, Status


def read(folder, model, steps):
    with np.load(folder/f"{model}_890_{steps}.npz") as f:
        return dict(f)


def diff(a,b):
    if not np.array_equal(a["angle"],b["angle"]):
        raise ValueError("Camera angles differ")
    mask = (a["status"]==Status.ESCAPED) & (b["status"]==Status.ESCAPED)
    valid = mask & (a["peak"]<1e-7) & (b["peak"]<1e-7)
    distance = np.linalg.norm(a["state"][:,:3]-b["state"][:,:3],axis=1)
    return dict(common=int(mask.sum()), changed=int((a["status"]!=b["status"]).sum()),
                max_distance=distance[mask].max(), passing=int(valid.sum()),
                median_passing=np.median(distance[valid]), max_passing=distance[valid].max())


def run(folder):
    if not (folder/"adm_890_1152.npz").exists():
        case((Orbit(SAMPLE),folder,890,"adm",1152))
    result = {m:[diff(read(folder,m,n),read(folder,m,n*2)) for n in (144,288)] for m in MODELS}
    fine = read(folder,"adm",1152)
    result["adm_extra"] = diff(read(folder,"adm",576),fine)
    result["adm_fine_peak_escaped"] = fine["peak"][fine["status"]==Status.ESCAPED].max()
    result["sks_adm_576"] = diff(read(folder,"sks",576),read(folder,"adm",576))
    return result


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    data = run(folder)
    with (folder/"lens.json").open("x") as f:
        json.dump(data,f,indent=2,allow_nan=False)
