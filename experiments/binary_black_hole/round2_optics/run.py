"""Run E18/E21, retain arrays, diagnostic figures, no movie/production symbols."""
import argparse
import json
from pathlib import Path

import numpy as np

from engines.binary_black_hole.physics.orbit import Orbit
from engines.binary_black_hole.physics.candidates import Candidate
from engines.binary_black_hole.physics.metric import FLAT, kerr_term
from engines.binary_black_hole.optics.jacobi import trace_beam
from experiments.binary_black_hole.round2_optics.diagnostic_map import ray_grid, magnification, pixel_grid, Status

SAMPLE = Path(__file__).resolve().parents[3]/"engines/binary_black_hole/examples/gw150914.npz"


class Single:
    def __init__(self, spin):
        self.spin=spin

    def metric(self,t,x):
        return self.raw(t,x)

    def raw(self,t,x):
        return np.broadcast_to(FLAT,np.asarray(x).shape[:-1]+(4,4)) if self.spin is None else FLAT+kerr_term(x,1.,self.spin,np.zeros(3),np.zeros(3))


def beams(orbit,out):
    rows={}
    for name,metric,t in [("flat",Single(None),0.),("schwarzschild",Single(0.),0.),
                          ("kerr",Single(.6),0.),("adm",Candidate(orbit,"adm"),898.),
                          ("adm_wide",Candidate(orbit,"adm",start=-12.),898.)]:
        runs=[]
        for step in (.006,.003,.0015):
            data=trace_beam(metric,t,(8.,0.,.3),(-.72,.63,.22),4.,stencil=step)
            runs.append(data)
        np.savez_compressed(out/f"beam_{name}.npz",**runs[-1])
        rows[name]=dict(max_abs_null_screen_weyl_trace_and_asym=np.max(abs(runs[-1]["defects"]),axis=0).tolist(),
                        final_det=runs[-1]["det"][-1],peak_ricci_sp=np.max(abs(runs[-1]["tidal"][:,1])),
                        peak_weyl_sp=np.max(abs(runs[-1]["tidal"][:,2])),
                        h_sequence=[.006,.003,.0015],
                        max_adjacent_tidal_change=[np.max(abs(a["tidal"]-b["tidal"])) for a,b in zip(runs,runs[1:])])
        if name=="flat":
            rows[name]["max_abs_jacobi_error"]=np.max(abs(runs[-1]["jacobi"]-runs[-1]["affine"][:,None,None]*np.eye(2)))
    return rows


def fig_map(path,data,t,label):
    from matplotlib.figure import Figure
    status=data["status"]; good=status==Status.ESCAPED; p=data["xyz"]
    angle=np.arctan2(p[...,1],p[...,0]); lat=np.arcsin(np.clip(p[...,2]/13,-1,1))
    sky=np.empty(p.shape)
    quadrants=np.array([[.17,.52,.85],[.3,.72,.4],[.85,.45,.24],[.65,.36,.75]])
    sky[:]=quadrants[(np.floor((angle+np.pi)/(np.pi/2)).astype(int)%4)]
    grid = (abs(np.sin(12*angle))<.25)|(abs(np.sin(12*lat))<.25)
    sky[grid]*=.45
    sky[~good]=[.95,.08,.75]
    sky[status==Status.METRIC_INVALID]=[.95,.6,.08]
    palette=np.array([[.95,.08,.75],[.2,.7,.48],[.2,.7,.48],[.05,.05,.05],
                      [.95,.6,.08],[.5,.45,.45],[.8,.2,.2]])
    fig=Figure(figsize=(11,7),layout="constrained")
    ax=fig.subplots(2,3)
    fig.suptitle(f"E21 finite background r=13M | t={t}M | {label} | {status.shape[0]}²")
    for axis,img,title in zip(ax.ravel(),
            [sky,palette[status],data["travel_time"],
             data["observer_over_emitter_frequency"],np.log10(np.maximum(data["peak_null_error"],1e-17)),
             np.log10(data["magnification_proxy"])],
            ["Sky grid / unresolved magenta","Status / invalid orange","Elapsed coordinate time / M",
             "Frequency ratio obs/em","log10 peak null error","log10 solid-angle proxy"]):
        el=axis.imshow(img);axis.set_title(title);axis.set_axis_off()
        if img.ndim==2:fig.colorbar(el,ax=axis,shrink=.85)
    fig.savefig(path,dpi=150)


def compare_wide(orbit,out):
    rows={}
    # Use matched 32² grids to compare the transition choices without
    # conflating pixel-center changes from different resolution layouts.
    for name,start in [("frozen",-8.),("wide",-12.)]:
        model=Candidate(orbit,"adm",start=start)
        rows[name]=ray_grid(model,898.,pixel_grid(32),max_step=.14)
        a=rows[name]
        a["magnification_proxy"]=magnification(a,13.,.78)
        np.savez_compressed(out/f"wide_compare_{name}.npz",**a)
        fig_map(out/f"wide_compare_{name}.png",a,898.,name)
    return dict(**{k:summarize(v) for k,v in rows.items()}, difference=delta(*rows.values()))


def duration_line(orbit,out):
    rows={}
    u=pixel_grid(64)[32,:]
    for t in (895.,898.,900.):
        for tag,start in (("frozen",-8.),("wide",-12.)):
            model=Candidate(orbit,"adm",start=start)
            a=ray_grid(model,t,u,max_step=.14,duration=28.)
            b=ray_grid(model,t,u,max_step=.14,duration=52.)
            rows[f"{t}_{tag}"]=dict(short_28=summarize(a), long_52=summarize(b),
                                   difference=delta(a,b),
                                   additional_escapes=int(np.count_nonzero((a["status"]==0)&(b["status"]==1))))
            np.savez_compressed(out/f"duration_{t}_{tag}.npz",**b)
    return rows


def summarize(a):
    esc=a["status"]==Status.ESCAPED
    return dict(counts={s.name:int(np.count_nonzero(a["status"]==s)) for s in Status},
                max_null_escaped=float(np.max(a["peak_null_error"][esc],initial=0.)))


def delta(a,b):
    ok=(a["status"]==1)&(b["status"]==1)
    rms=lambda d:float(np.sqrt(np.mean(d**2))) if d.size else None
    return dict(status_mismatch=int(np.count_nonzero(a["status"]!=b["status"])),
                common_finite_background=int(ok.sum()),
                sphere_xyz_rms_M=rms(a["xyz"][ok]-b["xyz"][ok]),
                travel_rms_M=rms(a["travel_time"][ok]-b["travel_time"][ok]),
                frequency_rms=rms(a["observer_over_emitter_frequency"][ok]-b["observer_over_emitter_frequency"][ok]))


def maps(orbit,out,n,m,quick):
    entries={}
    results={}
    for label,t,size,h in ([("adm",898.,n,.28),("adm",898.,n,.14),
                             ("adm",898.,m,.14),("sks",898.,n,.14)] if not quick else [("adm",898.,n,.28)]):
        key=f"{label}_{size}_{h}"
        if key in results:continue
        a=ray_grid(Candidate(orbit,label),t,pixel_grid(size),max_step=h)
        a["magnification_proxy"]=magnification(a,13.,.78)
        np.savez_compressed(out/f"{key}.npz",**a)
        fig_map(out/f"{key}.png",a,t,label)
        entries[key]=summarize(a);results[key]=a
    if not quick:
        ref=results[f"adm_{n}_0.14"]
        entries["same_pixel_step_refinement"]=delta(results[f"adm_{n}_0.28"],ref)
        entries["SKS_vs_ADM_same_pixels"]=delta(ref,results[f"sks_{n}_0.14"])
        # Exact common centers for the m=3n refinement grid, no interpolation.
        if m % n == 0 and (m//n)%2 == 1:
            b=results[f"adm_{m}_0.14"]
            entries["same_pixel_spatial_refinement"]=delta(ref,{k:v[(m//n)//2::m//n,(m//n)//2::m//n] for k,v in b.items()})
        entries["unresolved_fraction_vs_resolution"]={str(k):float(np.mean(results[f"adm_{k}_0.14"]["status"]!=1)) for k in (n,m)}
    return entries


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--n",type=int,default=64)
    p.add_argument("--m",type=int,default=96)
    p.add_argument("--quick",action="store_true")
    p.add_argument("--part",choices=["beams","maps","wide","duration","both"],default="both")
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    o=Orbit(SAMPLE)
    for name,fn in [("beams",lambda:beams(o,a.output)),("maps",lambda:maps(o,a.output,a.n,a.m,a.quick)),
                    ("wide",lambda:compare_wide(o,a.output)),("duration",lambda:duration_line(o,a.output))]:
        if a.part in ("both",name):
            (a.output/f"{name}.json").write_text(json.dumps(fn(),indent=2,allow_nan=False)+"\n")
