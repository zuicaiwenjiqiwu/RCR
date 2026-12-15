"""E35/E37: dynamic optically thin disk keyframes with explicit missing-light masks."""
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from engines.binary_black_hole.backends.opencl import normalized as device
from engines.binary_black_hole.physics.candidates import Candidate
from engines.binary_black_hole.physics.orbit import Orbit, EARLIEST
from engines.binary_black_hole.physics.ray import tetrad
from experiments.binary_black_hole.round2_optics.run import SAMPLE, pixel_grid
from experiments.binary_black_hole.round4_optics.normalized import initial

TIMES = (450, 800, 875, 895, 898, 910)
EXPOSURE = 4.
RADIUS = 16.
POSITION = np.array([0., 11., 2.65])
PALETTE = np.array([[168,42,191],[81,182,169],[0,0,0],[0,0,0],
                    [204,143,69],[177,75,32],[214,51,84]],np.uint8)
STATUS = {0:"unresolved at budget",1:"finite background",4:"metric invalid",
          5:"time domain exceeded",6:"integration failed"}


def camera(model,t,width):
    """Unit Eulerian-energy launch on an orthonormal observer screen."""
    if width < 16 or width % 16:
        raise ValueError("Width must be a positive multiple of 16")
    height=width*9//16
    g=model.metric(t,POSITION)
    e=tetrad(g)
    # Project the center direction into the orthonormal spatial frame.
    z=(-POSITION @ g[1:,1:]) @ e[1:,1:].T
    z/=np.linalg.norm(z)
    right=np.cross(z,[0.,0.,1.])
    right/=np.linalg.norm(right)
    up=np.cross(right,z)
    col=(np.arange(width)+.5-width/2)/(width/2)
    row=(height/2-np.arange(height)-.5)/(width/2)
    v=z+.96*(col[None,:,None]*right+row[:,None,None]*up)
    v/=np.linalg.norm(v,axis=-1,keepdims=True)
    p=((e[0]-v @ e[1:]) @ g)[...,1:]
    P=np.linalg.norm(p,axis=-1,keepdims=True)
    return np.ascontiguousarray(np.concatenate((np.broadcast_to(POSITION,p.shape),p/P,np.log(P)),axis=-1))


@lru_cache(maxsize=8)
def compile_kernel(kind,match,derivative,quality="legacy"):
    import pyopencl as cl
    if kind not in ("gpu","cpu") or derivative not in ("analytic","central"):
        raise ValueError("Unsupported OpenCL request")
    ds=[d for p in cl.get_platforms() for d in p.get_devices()
        if d.type & getattr(cl.device_type,kind.upper()) and match.lower() in d.name.lower()]
    if len(ds)!=1 or "cl_khr_fp64" not in ds[0].extensions.split():
        raise RuntimeError("Need exactly one FP64-capable OpenCL device (set --match)")
    ctx=cl.Context(ds)
    q=cl.CommandQueue(ctx,properties=cl.command_queue_properties.PROFILING_ENABLE)
    files=[Path(device.__file__).with_suffix(".cl")]
    flags=["-DFP64=1"]
    if derivative=="analytic":
        files.append(files[0].with_name("analytic.cl"))
        flags.append("-DANALYTIC=1")
    files.append(Path(__file__).with_name("disk.cl"))
    source="\n".join(p.read_text(encoding="utf-8") for p in files)
    levels={"legacy":0,"film_midpoint":1,"film":8,"film_dense":16,"film_smooth":8,"film_unshifted":8}
    if quality not in levels:
        raise ValueError("Unsupported transfer sampling")
    source=f"#define DISK_LEVEL {levels[quality]}\n"+source
    if quality in {"film_smooth","film_unshifted"}:
        source="#define SMOOTH_DISK 1\n"+source
    if quality=="film_unshifted":
        source="#define NO_G4 1\n"+source
    kernel=cl.Kernel(cl.Program(ctx,source).build(options=flags),"disk_trace")
    return cl,ds[0],q,kernel,hashlib.sha256(source.encode()).hexdigest()


def render(model,t,state,budget,step,kind,match,derivative,radius=RADIUS,tile=8192,*,quality="legacy",split_M=None):
    start=perf_counter()
    if not np.isfinite([t,budget,step,radius]).all() or not 0 < step <= .25 or budget<step*2 or t-budget<EARLIEST:
        raise ValueError("Bad integration domain")
    n=round(budget/step)
    if n>20000 or abs(n*step-budget)>1e-9 or n%2:
        raise ValueError("Budget must have an even integer step count <= 20000")
    split=n//2 if split_M is None else round(split_M/step)
    if not 0<split<n or (split_M is not None and abs(split_M-step*split)>1.e-9):
        raise ValueError("Checkpoint must be an interior timestep")
    shape=state.shape[:-1]
    if (state.shape[-1]!=7 or not state.size or not np.isfinite(state).all()
            or not np.allclose(np.linalg.norm(state[...,3:6],axis=-1),1.,rtol=0,atol=1e-7)
            or np.max(np.linalg.norm(state[...,:3],axis=-1))>=radius or radius<13):
        raise ValueError("Bad initial data or invalid sphere")
    table=device.orbit_table(model,t,step,n)
    src=np.ascontiguousarray(state.reshape(-1,7),dtype=np.float64)
    cl,dev,q,kernel,digest=compile_kernel(kind,match,derivative,quality)
    mf=cl.mem_flags
    tb=cl.Buffer(q.context,mf.READ_ONLY|mf.COPY_HOST_PTR,hostbuf=table)
    matter=device.orbit_table(Candidate(model.orbit,'adm',start=-8.),t,step,n)
    mb=cl.Buffer(q.context,mf.READ_ONLY|mf.COPY_HOST_PTR,hostbuf=matter)
    cap=min(tile,len(src))
    ib=cl.Buffer(q.context,mf.READ_ONLY,cap*7*8)
    ob=cl.Buffer(q.context,mf.WRITE_ONLY,cap*18*8)
    sb=cl.Buffer(q.context,mf.WRITE_ONLY,cap*4)
    vals=np.empty((len(src),18),float)
    status=np.empty(len(src),np.int32)
    ns=0
    for base in range(0,len(src),cap):
        sl=slice(base,min(len(src),base+cap))
        cl.enqueue_copy(q,ib,src[sl],is_blocking=False)
        ev=kernel(q,(sl.stop-sl.start,),None,tb,mb,ib,ob,sb,np.int32(n),np.float64(step),
                  np.float64(radius),np.float64(t),np.float64(model.orbit.common),
                  np.float64(model.orbit.mf),np.int32(split))
        cl.enqueue_copy(q,vals[sl],ob,is_blocking=False)
        cl.enqueue_copy(q,status[sl],sb,is_blocking=True)
        ns+=ev.profile.end-ev.profile.start
    if not np.isin(status,list(STATUS)).all() or not np.isfinite(vals[:,:8]).all() or (vals[:,:7]<0).any():
        raise RuntimeError("Invalid raw transfer result")
    if not np.allclose(vals[:,0],vals[:,4:7].sum(1),rtol=2e-12,atol=1.e-15):
        raise RuntimeError("Bolometric components do not close")
    return (vals.reshape((*shape,18)),status.reshape(shape).astype(np.uint8),
            dict(device=dev.name.strip(),device_type=kind,precision="fp64",driver=dev.driver_version,
                 derivative=derivative,quality=quality,source_sha256=digest,kernel_s=ns*1e-9,wall_s=perf_counter()-start))


def tail_bound(gmax,duration):
    """A posteriori audit of the sampled finite suffix, *not* an infinite bound."""
    # Up to two unit mini components plus the common component <= .352.
    # Eulerian speed < .5; D=E_e/E_n in [1/sqrt(3),sqrt(3)], alpha<=1,
    # g_e^4 D <= 3^(3/2) g_n^4.
    gmax=np.asarray(gmax)
    if not np.isfinite(gmax).all() or (gmax<0).any() or not np.isfinite(duration) or duration<0:
        raise ValueError("Expected a nonnegative finite shift and duration")
    return 2.352*3**1.5*duration*gmax**4


def audit(values,status,budget,*,split_M=None):
    split_M=budget/2 if split_M is None else split_M
    if not 0<split_M<budget:
        raise ValueError("Expected interior checkpoint")
    late=np.isfinite(values[...,11]) & np.isin(status,[0,1])
    bound=tail_bound(values[...,16][late],budget-split_M)
    add=values[...,9][late]
    if not np.all(add<=bound*(1+1e-11)+1e-300):
        raise RuntimeError("Finite interval upper bound violated")
    unresolved=status==0
    return dict(split_M=split_M,checked_suffixes=int(late.sum()),
                finite_tail_bound_below_1e_6=int(np.count_nonzero(bound<1.e-6)),
                max_sampled_bound=float(bound.max(initial=0.)),max_measured_added_light=float(add.max(initial=0.)),
                unresolved=int(unresolved.sum()),unresolved_with_foreground=int((unresolved&(values[...,0]>0)).sum()),
                final_ln_E_n_range=[float(np.min(values[...,8][unresolved])),float(np.max(values[...,8][unresolved]))] if unresolved.any() else None,
                infinite_tail_bound=None,early_stops=0,captured=0)


def srgb(linear):
    x=1.-np.exp(-EXPOSURE*np.maximum(linear,0.))
    return np.uint8(np.rint(255*np.where(x<.0031308,12.92*x,1.055*x**(1/2.4)-.055)))


def save(out,values,status,diff,report):
    out.mkdir(parents=True,exist_ok=True)
    rgb=values[...,:3]
    g=np.full(status.shape,np.nan)
    np.divide(values[...,3],values[...,0],out=g,where=values[...,0]>0)
    np.save(out/"frequency_shift.npy",g)
    np.save(out/"status.npy",status)
    np.save(out/"disk_linear.npy",rgb)
    np.savez_compressed(out/"radiance.npz",components=values[...,4:7],steps_M=values[...,7],
                        ln_E_n=values[...,8],late=values[...,9],split=values[...,10],
                        split_ln_E_n=values[...,11],peak_norm_drift=values[...,12],
                        xyz=values[...,13:16],max_late_eulerian_g=values[...,16],L=values[...,17])
    img=srgb(rgb)
    # Foreground is retained everywhere; indicate uncertainty, never paint an inferred shadow.
    optical=img.copy()
    y,x=np.indices(status.shape)
    mask=status!=1
    opacity=np.where((x+y)%10<2,.23,.035)[...,None]
    opacity=np.where((status>=4)[...,None],.8,opacity)
    optical[mask]=np.uint8(np.rint((img*(1-opacity)+PALETTE[status]*opacity)[mask]))
    for name,data in [("accretion_disk",img),("optical",optical),("ray_status",PALETTE[status]),
                      ("causal_uncertainty",mask.astype(np.uint8)*255),("model_difference",srgb(diff))]:
        Image.fromarray(data).save(out/(name+".png"))
    (out/"render_validation.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def run(args):
    o=Orbit(SAMPLE)
    outputs=[]
    for t in args.times:
        frames={}
        for name,start in (("v1",-8.),("wide",-12.)):
            model=Candidate(o,"adm",start=start)
            state=camera(model,t,args.width)
            values,status,info=render(model,t,state,args.budget,args.step,args.device,args.match,args.derivative)
            summary=dict(model=name,window_M=[start,3.],time_M=t,width=args.width,height=state.shape[0],
                         camera=POSITION.tolist(),screen_half_width=.96,background_radius_M=RADIUS,
                         geometry="dynamic ADM-SKS, no validated capture",
                         transfer="optically thin midpoint bolometric g^4 j dℓ_e; partial foreground on unresolved rays",
                         emission="prescribed two tapered minis + shared disk; no fog/sky/absorption/merger flash",
                         matter_table="V1 frozen centers in both metrics; local metric determines velocity normalization",
                         controls=dict(fog="omitted by design",sky="vacuum",absorption=False,synthetic_flash=False,
                                       mini_aspect=.089,common_aspect=.073,speed_coefficient=.72),
                         exposure=EXPOSURE,display="fixed 1-exp(-exposure*linear), sRGB; hatch on unresolved",
                         frequency_shift="bolometric-weighted camera / emitter; NaN if no gas contribution",
                         opencl=info,step_M=args.step,budget_M=args.budget,status_legend=STATUS,
                         counts={int(k):int((status==k).sum()) for k in STATUS},
                         rgb_mean=values[...,:3].mean(axis=(0,1)).tolist(),
                         component_means=values[...,4:7].mean(axis=(0,1)).tolist(),
                         max_norm_drift=float(np.max(values[...,12])),tail=audit(values,status,args.budget))
            frames[name]=(values,status,summary)
            print(t,name,summary["counts"],info["kernel_s"],flush=True)
        va,sa,_=frames["v1"]; vb,sb,_=frames["wide"]
        diff=abs(va[...,:3]-vb[...,:3])
        for name,(values,status,report) in frames.items():
            report["model_difference"]=dict(type="absolute difference of partial linear disk RGB, fixed exposure",
                mean_absolute=float(diff.mean()),status_changes=int(np.count_nonzero(sa!=sb)))
            save(args.output/str(t)/name,values,status,diff,report)
            outputs.append(report)
        (args.output/"summary.json").write_text(json.dumps(outputs,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return outputs


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--width",type=int,default=256)
    p.add_argument("--device",choices=["gpu","cpu"],default="gpu")
    p.add_argument("--match",default="")
    p.add_argument("--derivative",choices=["analytic","central"],default="analytic")
    p.add_argument("--times",type=int,nargs="+",default=TIMES)
    p.add_argument("--budget",type=float,default=80.)
    p.add_argument("--step",type=float,default=.25)
    a=p.parse_args()
    if a.output.exists() and any(a.output.iterdir()):
        p.error("Use an empty output folder; no previous measurements are overwritten")
    if any(any(r["counts"][k] for k in (4,5,6)) for r in run(a)):
        raise SystemExit("Some rays failed; see validation report")
