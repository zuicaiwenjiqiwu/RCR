"""E36 / E39: compare CPU FP64 E29, original E33 and analytic OpenCL."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np

from engines.binary_black_hole.backends.opencl import normalized
from engines.binary_black_hole.physics.analytic import metric_gradient
from engines.binary_black_hole.physics.candidates import Candidate
from engines.binary_black_hole.physics.orbit import Orbit
from experiments.binary_black_hole.round2_optics.run import SAMPLE, pixel_grid
from experiments.binary_black_hole.round4_optics import normalized as reference
from experiments.binary_black_hole.opencl_diagnostics.run import compare

MODES={"central64":("central","fp64"),"analytic64":("analytic","fp64"),
       "mixed":("analytic","mixed"),"analytic32":("analytic","fp32")}


def derivative_sweep(orbit):
    rng=np.random.default_rng(36)
    points=rng.normal(size=(64,3))
    points *= np.linspace(1.,12.,len(points))[:,None]/np.linalg.norm(points,axis=1)[:,None]
    rows=[]
    for start in (-8.,-12.):
        model=Candidate(orbit,"adm",start=start)
        for t in (450.,800.,875.,895.,898.,910.):
            grad=metric_gradient(model,t,points)
            scale=np.maximum(1.,abs(grad).max(axis=(-1,-2,-3)))
            errors=[]
            for h in (1.e-3,1.e-4,1.e-5,1.e-6):
                delta=h*np.eye(3)
                fd=(model.raw(t,points[:,None]+delta)-model.raw(t,points[:,None]-delta))/(2*h)
                error=abs(grad-fd).max(axis=(-1,-2,-3))/scale
                errors.append(dict(h=h,max=float(error.max()),p95=float(np.quantile(error,.95))))
            rows.append(dict(start=start,t=t,errors=errors))
    return dict(points_per_case=len(points),seed=36,rows=rows,
                gate_passed=all(row["errors"][2]["max"]<1.e-6 for row in rows))


def gate(row):
    return (row["status_differences"]==0 and row["common_sphere"]>0
            and row["finite_frequency_common"]==row["common_sphere"]
            and row["endpoint_max_M"]<1.e-3 and row["log_frequency_max_abs"]<1.e-3
            and row["bad_status"]==0 and row["all_finite"])


def run(args):
    import pyopencl as cl
    orbit=Orbit(SAMPLE)
    model=Candidate(orbit,"adm",start=-8. if args.model=="v1" else -12.)
    uv=pixel_grid(args.n)
    y=reference.initial(model,args.time,uv).reshape(args.n,args.n,7)
    kw=dict(budget=args.budget,step=args.step)
    start=perf_counter()
    ref=reference.trace(model,args.time,uv,**kw)
    cpu=perf_counter()-start
    sweep=derivative_sweep(orbit)
    results={}
    for key in args.modes:
        derivative,precision=MODES[key]
        samples=[]
        for _ in range(args.repeat):
            out=normalized.trace(model,args.time,y,derivative=derivative,precision=precision,
                                 device_type=args.device,match=args.match,tile_rays=args.tile_rays,**kw)
            samples.append(out["opencl"])
        counts={int(k):int(v) for k,v in zip(*np.unique(out["status"],return_counts=True))}
        row=compare(ref,out)
        row.update(counts=counts,opencl=samples,bad_status=int(np.count_nonzero(out["status"]>1)),
                   all_finite=bool(np.isfinite(out["state"]).all() and np.isfinite(out["log_energy"]).all()))
        unresolved=(ref["status"]==0)&(out["status"]==0)
        row["unresolved_log_energy_max_abs"]=float(np.max(
            abs(out["log_energy"][unresolved]-ref["log_energy"][unresolved]))) if unresolved.any() else None
        row["reference_gate_passed"]=gate(row)
        results[key]=row
    return dict(time=args.time,model=args.model,n=args.n,budget=args.budget,step=args.step,
                sample_sha256=hashlib.sha256(SAMPLE.read_bytes()).hexdigest(),cpu_fp64_s=cpu,
                environment=dict(python=platform.python_version(),numpy=np.__version__,pyopencl=cl.VERSION_TEXT),
                derivative_control=sweep,results=results,
                validated_analytic64=sweep["gate_passed"] and results["analytic64"]["reference_gate_passed"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--device",choices=["gpu","cpu"],default="gpu")
    p.add_argument("--match",default="")
    p.add_argument("--model",choices=["v1","wide"],default="v1")
    p.add_argument("--time",type=float,default=898.)
    p.add_argument("--n",type=int,default=32)
    p.add_argument("--step",type=float,default=.25)
    p.add_argument("--budget",type=float,default=160.)
    p.add_argument("--modes",nargs="+",choices=MODES,default=list(MODES))
    p.add_argument("--repeat",type=int,default=2)
    p.add_argument("--tile-rays",type=int,default=65536)
    args=p.parse_args()
    if args.n<2 or args.repeat<1 or "analytic64" not in args.modes:
        p.error("Require n >= 2, repeat >= 1 and analytic64")
    args.output.mkdir(parents=True,exist_ok=True)
    report=run(args)
    dest=args.output/"validation.json"
    dest.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    for name,row in report["results"].items():
        print(name, {k:v for k,v in row.items() if k!="opencl"}, "last sample:",row["opencl"][-1])
    print("analytic64 gate:",report["validated_analytic64"])
    return 0 if report["validated_analytic64"] else 1


if __name__=="__main__":
    raise SystemExit(main())
