"""E50 independent P2 probe: terminal seed sensitivity vs grid resolution."""
import argparse
import json
from pathlib import Path

import numpy as np

from engines.binary_black_hole.physics.candidates import Candidate
from engines.binary_black_hole.physics.orbit import Orbit
from experiments.binary_black_hole.round2_optics.run import SAMPLE
from .solver import evolve


def run():
    orbit=Orbit(SAMPLE)
    model=Candidate(orbit,"adm")
    times=np.arange(887., 882.99, -.25)
    result=dict(method="WENO5/SSP-RK3; experimental V1; no topology/capture conclusion",
                cfl=.68, extent_M=4, terminal_time_M=orbit.common+5, runs=[])
    for width in (20,26,32):
        for scale in (.995,1.0,1.005):
            rows=[]
            first=None
            for row,_,_ in evolve(model.metric,orbit,times,width,seed_scale=scale):
                row["t"]=float(row["t"])
                rows.append(row)
                if (first is None and row["closed_candidate"] and len(row["interior_sizes"])==2
                        and row["components26"]==2):
                    first=row["t"]
            result["runs"].append(dict(n=width,seed_scale=scale,first_dual_detected_M=first,samples=rows))
            print(width,scale,first,flush=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x",encoding="utf-8") as f:
        json.dump(run(),f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
