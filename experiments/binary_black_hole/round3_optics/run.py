"""E24/E28 CLI: run fixed-grid chase and selected optical beams."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

from engines.binary_black_hole.merger.transition import Transition, TransitionCandidate, Window
from engines.binary_black_hole.physics.candidates import Candidate
from engines.binary_black_hole.physics.orbit import Orbit
from experiments.binary_black_hole.round2_optics.run import SAMPLE, Single, pixel_grid
from .beam_integrals import beam_integrals
from .long_trace import trace_budget, Reason, POSITION, RADIUS, FIELD

CAMERA_TIME=898.


def configurations(o):
    # Paired with the E27 treatment protocol; no implicit replacement of V1.
    center=Window(-12.,3.,"septic")
    transition=Transition(Window(-8.,3.,"septic"),Window(-8.,1.,"septic"),center,center,"center_derivative")
    return {"frozen":Candidate(o,"adm"),"wide":Candidate(o,"adm",start=-12.),
            "staggered-kinematic":TransitionCandidate(o,model="adm",transition=transition)}


def json_out(path, report):
    path.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")


def maps(out,n,requested):
    o=Orbit(SAMPLE)
    models=configurations(o)
    requested=requested or list(models)+["frozen-fine"]
    for key in requested:
        h=.125 if key=="frozen-fine" else .25
        model=models[key.removesuffix("-fine")]
        a=trace_budget(model,CAMERA_TIME,pixel_grid(n),step=h)
        np.savez_compressed(out/f"budget_{key}.npz",**a)
    archive_maps(out)

def archive_maps(out):
    data=load_maps(out)
    report=dict(camera=[CAMERA_TIME,*POSITION],radius=RADIUS,field=FIELD,
                sample_sha256=hashlib.sha256(SAMPLE.read_bytes()).hexdigest(),
                configurations={})
    for key,d in data.items():
        rows=[]
        for i,b in enumerate(d["budgets"]):
            for j,c in enumerate(d["caps"]):
                counts={r.name:int(np.count_nonzero(d["reason"][i,j]==r)) for r in Reason}
                esc=d["reason"][i,j]==Reason.SPHERE
                guard=d["reason"][i,j]==Reason.MOMENTUM_GUARD
                errors=d["residual"][i,j][esc]
                rows.append(dict(budget=b,cap=c,counts=counts,
                         max_null_escaped=float(np.max(errors,initial=0.)),
                         escape_null_above_1e_minus_4=int(np.count_nonzero(errors>1.e-4)),
                         median_guard_lookback=float(np.median(d["elapsed"][i,j][guard])) if guard.any() else None))
        report["configurations"][key]=dict(grid=list(d["uv"].shape[:2]),rows=rows)
    if "frozen" in data:
        a=data["frozen"]
        report["window_checks"]={}
        for key in ("wide","staggered-kinematic"):
            if key not in data:
                continue
            b=data[key]; ra,rb=a["reason"][-1,-1],b["reason"][-1,-1]
            ok=(ra==Reason.SPHERE)&(rb==Reason.SPHERE)
            report["window_checks"][key]=dict(common=int(ok.sum()),status_differences=int(np.count_nonzero(ra!=rb)),
              xyz_rms_component_M=float(np.sqrt(np.mean((a["terminal_xyz"][ok]-b["terminal_xyz"][ok])**2))) if ok.any() else None)
    if "frozen-fine" in data:
        a,b=data["frozen"],data["frozen-fine"]; ok=(a["reason"][-1,-1]==Reason.SPHERE)&(b["reason"][-1,-1]==Reason.SPHERE)
        report["step_check"]=dict(common=int(ok.sum()),differences=int(np.count_nonzero(a["reason"][-1,-1]!=b["reason"][-1,-1])),
            xyz_rms_component_M=float(np.sqrt(np.mean((a["terminal_xyz"][ok]-b["terminal_xyz"][ok])**2))) if ok.any() else None)
    json_out(out/"budgets.json",report)
    plot_budgets(out,data)


def load_maps(out):
    return {p.stem.removeprefix("budget_"):dict(np.load(p)) for p in sorted(out.glob("budget_*.npz"))}


def plot_budgets(out,data):
    from matplotlib.figure import Figure
    fig=Figure(figsize=(10,4),layout="constrained"); ax,bx=fig.subplots(1,2)
    for key,d in data.items():
        reason=d["reason"][:,-1]
        axes=tuple(range(1,reason.ndim))
        ax.plot(d["budgets"],np.mean(reason==Reason.SPHERE,axis=axes)*100,".-",label=key)
        bx.plot(d["budgets"],np.mean(reason==Reason.BUDGET,axis=axes)*100,".-",label=key)
        bx.plot(d["budgets"],np.mean(reason==Reason.MOMENTUM_GUARD,axis=axes)*100,":",label=f"{key} guard")
    ax.set(xlabel="Lookback budget [M]",ylabel="Finite sphere crossings [%]")
    bx.set(xlabel="Lookback budget [M]",ylabel="Unresolved: budget (solid) / guard (dotted) [%]")
    ax.legend();bx.legend(fontsize=7);fig.savefig(out/"budgets.png",dpi=150)


def job(args):
    key, idx, uv, travel, expected, stencil=args
    if key in ("flat","kerr"):
        m=Single(None if key=="flat" else .6)
    else:
        m=configurations(Orbit(SAMPLE))[key]
    v=beam_integrals(m,CAMERA_TIME,uv,travel,stencil=stencil)
    if v["status"]=="finite_sphere":
        v["endpoint_difference_M"]=float(np.linalg.norm(np.array(v["xyz"])-expected)) if expected is not None else None
    return dict(model=key,index=list(idx),uv=list(uv),stencil=stencil,**v)


def beams(out,workers):
    data={k:v for k,v in load_maps(out).items() if k!="frozen-fine"}
    if set(data)!=set(configurations(Orbit(SAMPLE))):
        raise ValueError("Run all 3 base-step maps first")
    f=data["frozen"]
    mask=np.logical_and.reduce([d["reason"][-1,-1]==Reason.SPHERE for d in data.values()])
    uv=f["uv"]
    selected=set()
    # One brisk and one delayed escape from each quadrant.
    for sx in (-1,1):
        for sy in (-1,1):
            iy,ix=np.nonzero(mask&(sx*uv[...,0]>0)&(sy*uv[...,1]>0))
            order=np.argsort(f["elapsed"][-1,-1,iy,ix])
            for frac in (.2,.8):
                j=order[int(frac*(len(order)-1))]
                selected.add((int(iy[j]),int(ix[j])))
    pixels=sorted(selected)
    tasks=[]
    for key,d in data.items():
        for p in pixels:
            args=(key,p,uv[p],d["elapsed"][-1,-1][p],d["terminal_xyz"][p])
            tasks.append((*args,.006))
            if p==pixels[0]:
                tasks.append((*args,.003))
    tasks.extend((key,(-1,-1),(.6,.5),80.,None,.006) for key in ("flat","kerr"))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=list(pool.map(job,tasks))
    report_reports(out,pixels,uv,f["reason"][-1,-1],rows)


def report_reports(out,pixels,uv,reason,rows):
    from matplotlib.figure import Figure
    # Optical numerator is compared only on the identical set of independently
    # completed beams; don't substitute zero for failed or unsampled paths.
    models=sorted({a["model"] for a in rows}-{ "flat","kerr" })
    ok=[p for p in pixels if all(any(tuple(v["index"])==p and v["model"]==m and v["stencil"]==.006
                and v["status"]=="finite_sphere" and v["endpoint_difference_M"]<.005
                for v in rows) for m in models)]
    weights={p:FIELD**2/(1+FIELD**2*np.sum(uv[p]**2))**1.5 for p in ok}
    combined={}
    fig=Figure(figsize=(11,4),layout="constrained"); axes=fig.subplots(1,len(models))
    tiny=1e-12
    for ax,m in zip(axes,models):
        sparse=np.full(uv.shape[:2],np.nan)
        rows_m=[v for v in rows if v["model"]==m and v["stencil"]==.006 and tuple(v["index"]) in ok]
        den=sum(weights.values())
        combined[m]=dict(samples=len(rows_m),
            weighted_ricci_sq=float(sum(weights[tuple(v["index"])]*v["j_ricci"] for v in rows_m)/den) if den else None,
            weighted_weyl_sq=float(sum(weights[tuple(v["index"])]*v["j_weyl"] for v in rows_m)/den) if den else None)
        for v in rows_m:
            sparse[tuple(v["index"])]=np.log10(max(tiny,v["j_ricci"]))
        ax.imshow(np.where(reason==Reason.SPHERE,.92,.55),cmap="gray",vmin=0,vmax=1)
        fig.colorbar(ax.imshow(sparse,vmin=-12,vmax=-1,cmap="viridis"),ax=ax,label="log10 integrated Ricci²")
        ax.set(title=m,xlabel="pixel column",ylabel="pixel row")
    fig.suptitle("Sparse matched full-path samples only; gray regions are not measured")
    fig.savefig(out/"optical_samples.png",dpi=150)
    json_out(out/"beams.json",dict(denominator_floor=tiny,camera_time=CAMERA_TIME,
         common_accepted=[list(x) for x in ok],weighted_means=combined,rows=rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--part",choices=["maps","beams","report","all"],default="all")
    p.add_argument("--n",type=int,default=32)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--models",nargs="+")
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    if a.part in ("maps","all"):
        maps(a.output,a.n,a.models)
    if a.part in ("beams","all"):
        beams(a.output,a.workers)

    if a.part=="report":
        archive_maps(a.output)
