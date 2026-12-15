"""Repeatable benchmark. Run cpu-reference.js with the same sequence/config first."""
if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
import argparse
from engines.kerr.backends.opencl.gpu import GPU,plan,np,json,Path,time
from pipelines.hybrid.hybrid import display,image

def compare(g,f,opt,root,tag):
    hits=[]
    ref=[]
    index=f["index"]
    for j,p in enumerate(f["planes"]):
        a,stats,ms,h=g.run(p,opt.get("level",1),diagnostics=True)
        ref.append(np.fromfile(root/f"{index}-{j}.hits",np.float64).reshape(-1,8))
        hits.append(h.reshape(-1,8).astype(np.float64))
    u,v=np.concatenate(ref),np.concatenate(hits)
    same=u[:,3]==v[:,3]
    sky=same & (u[:,3]==1)
    disk=same & (u[:,3]==2)
    angle=np.arctan2(np.linalg.norm(np.cross(u[sky,:3],v[sky,:3]),axis=1),
                     np.sum(u[sky,:3]*v[sky,:3],axis=1))
    radius=np.abs(u[disk,0]-v[disk,0])
    phase=np.abs(np.angle(np.exp(1j*(u[disk,1]-v[disk,1]))))
    def summary(x):
        if not len(x): return None
        return dict(p50=float(np.median(x)),p99=float(np.percentile(x,99)),maximum=float(np.max(x)))
    hdr,ms,stats=g.frame(f,opt)
    cpu=np.fromfile(root/f"{index}.hdr",np.float32).reshape(hdr.shape)
    diff=np.abs(cpu.astype(float)-hdr)
    ev=2**(f["ev"]+opt.get("exposureEV",0))
    gpu8=display(hdr,ev,0)
    cpu8=display(cpu,ev,0)
    imgdiff=np.abs(gpu8.astype(float)-cpu8)
    image(root/f"{tag}-{index}.png",gpu8[:,:,::-1])
    image(root/f"{tag}-{index}-delta.png",np.clip(diff.max(axis=2)*255*100,0,255).astype(np.uint8))
    return dict(index=index,primary=len(same),mismatch=int((~same).sum()),skyRad=summary(angle),
                diskR=summary(radius),diskPsi=summary(phase),constraint=summary(v[:,6]),
                samples=sum(s["samples"] for s in stats),hdrMAE=float(diff.mean()),
                hdrRMSE=float(np.sqrt(np.mean(diff**2))),hdrMax=float(diff.max()),
                rgb8MAE=float(imgdiff.mean()),rgb8Max=float(imgdiff.max()))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("sequence")
    ap.add_argument("config")
    ap.add_argument("folder",type=Path)
    ap.add_argument("--device",default="NVIDIA")
    ap.add_argument("--runs",type=int,default=9)
    a=ap.parse_args()
    cpu=json.loads((a.folder/"cpu.json").read_text())
    ids=[r["index"] for r in cpu["frames"]]
    data=plan(a.sequence,a.config,min(ids),max(ids))
    frames=[f for f in data["frames"] if f["index"] in ids]
    opt=data["opt"]
    if cpu.get("config",opt)!=opt or Path(cpu.get("sequence",a.sequence)).resolve()!=Path(a.sequence).resolve():
        raise ValueError("CPU reference and GPU inputs differ")
    report=dict(cpu=cpu,config=opt,sequence=a.sequence)
    for prec in ("fp32","fp64"):
        start=time.perf_counter()
        g=GPU(data["lut"],prec,a.device)
        init=(time.perf_counter()-start)*1000
        report.update(device=g.dev.name,driver=g.dev.driver_version,units=g.dev.max_compute_units,
                      memory=g.dev.global_mem_size)
        def bench(frame,reps):
            g.frame(frame,opt)
            times=[]
            for _ in range(reps):
                t=time.perf_counter()
                hdr,ms,stats=g.frame(frame,opt)
                times.append([(time.perf_counter()-t)*1000,*ms])
            return np.array(times)
        sweep={}
        for n in (32,64,128,256):
            g.group=n
            sweep[n]=float(np.median(bench(frames[len(ids)//2],5)[:,0]))
        g.group=min(sweep,key=sweep.get)
        times=[bench(f,a.runs) for f in frames]
        comparisons=[compare(g,f,opt,a.folder,a.device+'-'+prec) for f in frames]
        med=np.median(np.concatenate(times),axis=0)
        report[prec]=dict(group=g.group,sweep=sweep,initMs=init,medianMs=med.tolist(),
            columns=["wall","primary","light","resolve","download"],runs=[t.tolist() for t in times],
            accuracy=comparisons)
        print(prec,g.dev.name,sweep,med,flush=True)
        del g
    (a.folder/f"{a.device}-report.json").write_text(json.dumps(report,indent=2))

if __name__=="__main__":main()
