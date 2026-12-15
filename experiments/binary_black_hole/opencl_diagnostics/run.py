"""E33: compare normalized OpenCL rays to CPU FP64 and render a diagnostic keyframe."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from engines.binary_black_hole.backends.opencl import normalized as device
from engines.binary_black_hole.physics.candidates import Candidate
from engines.binary_black_hole.physics.orbit import Orbit
from experiments.binary_black_hole.round2_optics.run import SAMPLE, pixel_grid
from experiments.binary_black_hole.round4_optics.normalized import initial, trace


def compare(ref, out):
    common=(ref["status"]==1)&(out["status"]==1)
    f=common&np.isfinite(ref["frequency"])&np.isfinite(out["frequency"])
    miss=int(np.count_nonzero(ref["status"]!=out["status"]))
    distance=np.linalg.norm(ref["state"][common,:3]-out["state"][common,:3],axis=1)
    return dict(common_sphere=int(common.sum()),status_differences=miss,
                disagreement_fraction=miss/ref["status"].size,
                endpoint_p95_M=float(np.quantile(distance,.95)) if common.any() else None,
                endpoint_max_M=float(np.max(distance)) if common.any() else None,
                log_frequency_max_abs=float(np.max(abs(ref["log_energy"][f]-out["log_energy"][f]))) if f.any() else None,
                finite_frequency_common=int(f.sum()))


def figure(path, out, ref, time, model):
    from matplotlib.figure import Figure
    from matplotlib.colors import ListedColormap, BoundaryNorm
    palette=ListedColormap(["#a82abf","#51b6a9","#7b7b7b","#7b7b7b","#cc8f45","#b14b20","#d63354"])
    fig=Figure(figsize=(10,3.3),layout="constrained"); a,b,c=fig.subplots(1,3)
    hit=out["status"]==1
    a.imshow(out["status"],interpolation="nearest",cmap=palette,norm=BoundaryNorm(np.arange(-.5,7.5),palette.N))
    a.set_title("Teal: sphere  /  magenta: unresolved")
    freq=np.full(hit.shape,np.nan)
    freq[hit]=-out["log_energy"][hit]
    f=b.imshow(freq,cmap="coolwarm",interpolation="nearest")
    fig.colorbar(f,ax=b,label="log(camera/sphere frequency)")
    b.set_title("Finite background frequency ratio")
    common=hit&(ref["status"]==1)
    error=np.full(hit.shape,np.nan)
    error[common]=np.log10(np.maximum(np.linalg.norm(out["state"][common,:3]-ref["state"][common,:3],axis=1),1.e-14))
    e=c.imshow(error,vmin=-10,vmax=0,cmap="magma",interpolation="nearest")
    fig.colorbar(e,ax=c,label="log₁₀(endpoint difference / M)")
    c.set_title("CPU FP64 difference, not model error")
    for ax in (a,b,c): ax.set(xticks=[],yticks=[])
    fig.suptitle(f"E33 • {model}, t={time:g}M • {out['opencl']['device_type'].upper()} OpenCL • {out['opencl']['precision']}")
    fig.savefig(path,dpi=160)


def run(args):
    model=Candidate(Orbit(SAMPLE),"adm",start=-12. if args.model=="wide" else -8.)
    uv=pixel_grid(args.n)
    state=initial(model,args.time,uv).reshape(args.n,args.n,7)
    if args.skip_reference:
        ref=None
        cpu_s=None
    else:
        start=perf_counter()
        ref=trace(model,args.time,uv,budget=args.budget,step=args.step)
        cpu_s=perf_counter()-start
    rows={}
    for p in args.precision:
        a=device.trace(model,args.time,state,budget=args.budget,step=args.step,
                       device_type=args.device,match=args.match,precision=p,tile_rays=args.tile_rays)
        stats={int(k):int(n) for k,n in zip(*np.unique(a["status"],return_counts=True))}
        rows[p]=dict(opencl=a["opencl"],counts=stats)
        if ref is not None:
            rows[p].update(compare(ref,a))
            m=rows[p]
            # Compare to the observed E24 half-step discretization scale (~2e-4 M RMS).
            # Any precision missing the shared gate remains diagnostic-only.
            rows[p]["reference_gate_passed"]=(m["status_differences"]==0
                and m["common_sphere"]>0 and m["finite_frequency_common"]==m["common_sphere"]
                and m["endpoint_max_M"]<1e-3 and m["log_frequency_max_abs"]<1e-3)
            figure(args.output/f"diagnostic_{p}.png",a,ref,args.time,args.model)
        np.savez_compressed(args.output/f"rays_{p}.npz",**{k:v for k,v in a.items() if k!="opencl"})
    return dict(camera_time_M=args.time,map_size=args.n,model=args.model,budget_M=args.budget,step_M=args.step,
                cpu_reference_s=cpu_s,validated_gpu=(args.device=="gpu" and rows.get("fp64",{}).get("reference_gate_passed",False)),
                status_meanings={0:"budget unresolved",1:"finite shell",4:"metric invalid",5:"time domain",6:"integration failure"},
                results=rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--device",choices=("cpu","gpu"),default="gpu")
    parser.add_argument("--match",default="")
    parser.add_argument("--precision",nargs="+",choices=("fp64","fp32"),default=["fp64","fp32"])
    parser.add_argument("--budget",type=float,default=160.)
    parser.add_argument("--step",type=float,default=.25)
    parser.add_argument("--n",type=int,default=32)
    parser.add_argument("--time",type=float,default=898.)
    parser.add_argument("--model",choices=("v1","wide"),default="v1")
    parser.add_argument("--tile-rays",type=int,default=65536)
    parser.add_argument("--skip-reference",action="store_true")
    args=parser.parse_args()
    if args.n<2:
        parser.error("require n >= 2")
    args.output.mkdir(parents=True,exist_ok=True)
    report=run(args)
    result=json.dumps(report,indent=2,allow_nan=False)
    (args.output/"validation.json").write_text(result+"\n",encoding="utf-8")
    print(result)
    if not report["results"].get("fp64",{}).get("reference_gate_passed",True):
        raise SystemExit(1)
