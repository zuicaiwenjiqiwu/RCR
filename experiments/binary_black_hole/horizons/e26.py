"""E26: compare continuous contact and independent null level-set evolution."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy

from engines.binary_black_hole.physics.candidates import Candidate
from .continuous import densify,trace
from .levelset import evolve,compare
from .run import Orbit,SAMPLE


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=Path("output/e26.json"))
    p.add_argument("--quick",action="store_true")
    p.add_argument("--section",choices=("all","sweeps","levelset","time-check","large-check"),default="all")
    p.add_argument("--level-times",type=float,nargs="+",default=[900.,895.])
    a = p.parse_args()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    o = Orbit(SAMPLE)
    out = dict(sweeps=[],levelset=[],sample_sha256=hashlib.sha256(SAMPLE.read_bytes()).hexdigest(),
               python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
               common=o.common,mass=o.mf,chi=o.chi)
    def write():
        a.output.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    models = [("frozen",Candidate(o,"adm").metric),
              ("wide",Candidate(o,"adm",start=-12).metric)]
    if a.section == "large-check":
        row,_ = trace(models[0][1],o,8192,883.,.5)
        out["sweeps"].append(dict(model="frozen",sampling="large_extended",**row))
        write()
        return
    if a.section == "time-check":
        for model,m in models:
            for dt in (.25,.125):
                row,_ = trace(m,o,512,883.,dt)
                out["sweeps"].append(dict(model=model,sampling="time_refinement",**row))
                write()
        return
    for model,m in (models if a.section != "levelset" else []):
        cases=[(64, .5,895.)] if a.quick else [(512,.25,875.),(2048,.25,875.)]
        for count,dt,stop in cases:
            row,mesh=trace(m,o,count,stop,dt)
            out["sweeps"].append(dict(model=model,sampling="uniform",**row))
            print(model,count,dt,stop,row["contacts"],row["first_vertex_face_t"],flush=True)
            write()
            if count==512:
                u=densify(mesh["directions"],mesh["faces"],mesh["flags"],512)
                refined,_=trace(m,o,len(u),stop,dt,directions=u)
                out["sweeps"].append(dict(model=model,sampling="adaptive",**refined))
                write()
        if not a.quick:
            # The largest mesh is budgeted only for a short merger band.
            row,_=trace(m,o,8192,895.,.5)
            out["sweeps"].append(dict(model=model,sampling="large_short",**row))
            write()
    static = SimpleNamespace(common=o.common-100,mf=o.mf,chi=o.chi)
    # A stationary control begins 5M after its own synthetic common time.
    tasks=[("stationary",Candidate(static,"adm").metric,static,static.common+3.5),
           ]
    tasks.extend((name,m,o,t) for name,m in models for t in a.level_times)
    for model,m,orb,stop in (tasks if a.section != "sweeps" else []):
        r,mesh=trace(m,orb,128,stop,.25)
        for n in ([16] if a.quick else [20,32,44]):
            grid,axis,f=evolve(m,orb,stop,n)
            check = (compare(axis,f,mesh["positions"][mesh["flags"]==0])
                     if grid["issue"] is None and r["issue"] is None else None)
            out["levelset"].append(dict(model=model,t=stop,grid=grid,
                                         generator_count=128,
                                         generator_masked=int(np.count_nonzero(mesh["flags"])),
                                         difference=check))
            print("levelset",model,n,check,flush=True)
            write()


if __name__ == "__main__":
    main()
