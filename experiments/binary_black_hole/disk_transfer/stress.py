"""E35 finite-suffix audit and E37 convergence warnings on a fixed camera."""
import argparse
import json
from pathlib import Path

import numpy as np

from .run import Candidate, Orbit, SAMPLE, audit, camera, initial, render, srgb, tail_bound


def step_check(a,b):
    """Compare frames at matching centers; integrate flux with rectilinear solid angle."""
    (x,s),(y,t)=a,b
    h,w=s.shape
    v,u=np.indices(s.shape)+.5
    omega=(1+((u-w/2)*1.92/w)**2+((v-h/2)*1.92/w)**2)**(-1.5)
    flux=lambda v: float((v[...,0]*omega).sum()*(1.92/w)**2)
    delta=np.max(abs(srgb(x[...,:3]).astype(float)-srgb(y[...,:3])),axis=-1)
    e=abs(flux(x)/flux(y)-1.)
    return dict(coarse_flux=flux(x),fine_flux=flux(y),relative_flux_error=e,
                status_changes=int(np.sum(s!=t)),display_max=float(delta.max()),
                display_p99=float(np.percentile(delta,99)),pixels_over_8_codes=int(np.sum(delta>8)),
                warning=bool(e>.01 or (delta>8).mean()>.01 or np.any(s!=t)))


def run(device,match,derivative):
    o=Orbit(SAMPLE)
    past=Path(__file__).parents[1]/"round4_optics"/"results"/"diagnostic.npz"
    with np.load(past) as data:
        uv=data["uv"]
        guard=data["old_guard"].astype(bool)
        reference={k:data[k] for k in data.files if "_0_" in k}
    output=dict(time_M=898,old_guard_count=int(guard.sum()),limits="discrete suffix only, vacuum boundary, no early stops",
                warning_policy="flux change >1%, >1% pixels changing by >8/255, or any status change",
                old_camera=dict(shape=[32,32],radius=13,position=[9,0,.35],budget_M=320),
                frame_camera=dict(shape=[54,96],radius=16,position=[0,11,2.65],budget_M=80))
    for name,start in (("frozen",-8.),("wide",-12.)):
        model=Candidate(o,"adm",start=start)
        rays=initial(model,898.,uv).reshape(32,32,7)
        reports=[]
        frames=[]
        for step in (.25,.125):
            a,s,info=render(model,898.,rays,320.,step,device,match,derivative,13.)
            if not np.isin(s,[0,1]).all():
                raise RuntimeError("E35 incomplete numerical integration")
            late=np.isfinite(a[...,11])
            common=late&(reference[name+"_0_status"]==0)
            bound=tail_bound(a[...,16][late],160.)
            report=audit(a,s,320.)
            report.update(step_M=step,device=info,
                          old_guard_unresolved=int((guard&(s==0)).sum()),
                          old_guard_sphere=int((guard&(s==1)).sum()),
                          changed_160_vs_archive=int(np.sum(late!=(reference[name+"_0_status"]==0))),
                          max_abs_logE_160_vs_archive=float(abs(a[...,11]-reference[name+"_0_log_energy"])[common].max()),
                          logE_160_quantiles=np.percentile(a[...,11][late],[0,50,100]).tolist(),
                          logE_320_quantiles=np.percentile(a[...,8][s==0],[0,50,100]).tolist(),
                          foreground_max=float(a[...,10][late].max()),
                          largest_bound_fraction=float((a[...,9][late]/bound).max()),
                          tail_nonzero=int(np.count_nonzero(a[...,9][late])))
            reports.append(report)
            v,tag,_=render(model,898.,camera(model,898.,96),80.,step,device,match,derivative)
            if not np.isin(tag,[0,1]).all():
                raise RuntimeError("E37 incomplete numerical integration")
            frames.append((v,tag))
        output[name]=dict(long_trace=reports,step_check=step_check(*frames))
    # The common component may be a very narrow annulus at early times.
    # V1 and wide are identical on the entire past light cone here.
    model=Candidate(o,"adm",start=-8.)
    frames=[]
    for step in (.25,.125,.0625):
        v,tag,_=render(model,450.,camera(model,450.,96),80.,step,device,match,derivative)
        if not np.isin(tag,[0,1]).all():
            raise RuntimeError("450M integration failed")
        frames.append((v,tag))
    output["early_450"]={f"{h}_vs_{h/2}":step_check(*frames[i:i+2])
                         for i,h in enumerate([.25,.125])}
    return output


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--device",choices=["gpu","cpu"],default="gpu")
    p.add_argument("--match",default="")
    p.add_argument("--derivative",choices=["analytic","central"],default="analytic")
    args=p.parse_args()
    result=run(args.device,args.match,args.derivative)
    with args.output.open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
