if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
import argparse
from concurrent.futures import ThreadPoolExecutor
from engines.kerr.backends.opencl.gpu import GPU,plan,Path,time,np
from pipelines.hybrid.hybrid import image,display,write

def main():
    start=time.perf_counter()
    ap=argparse.ArgumentParser()
    ap.add_argument("sequence")
    ap.add_argument("output",type=Path)
    ap.add_argument("config")
    ap.add_argument("first",type=int)
    ap.add_argument("last",type=int,nargs="?")
    ap.add_argument("--device",default="NVIDIA")
    ap.add_argument("--precision",choices=["fp32","fp64"],default="fp64")
    ap.add_argument("--group",type=int)
    ap.add_argument("--pano",action="store_true")
    args=ap.parse_args()
    last=args.last if args.last is not None else args.first
    data=plan(args.sequence,args.config,args.first,last)
    opt=data["opt"]
    args.output.mkdir(exist_ok=True,parents=True)
    if args.group is None:
        args.group=32 if args.precision=="fp32" and args.device=="NVIDIA" else 64
    gpu=GPU(data["lut"],args.precision,args.device,args.group)
    report=dict(device=gpu.dev.name,driver=gpu.dev.driver_version,precision=args.precision,
                group=args.group,pano=args.pano,opt=opt,frames={},cacheHit=gpu.cache_hit)
    def save(index,ev,hdr):
        base=args.output/f"{index:04}"
        rgb=display(hdr,2**(ev+opt.get("exposureEV",0)),0)
        image(base.with_suffix(".png"),rgb[:,:,::-1])
        if opt.get("linear") or args.pano:
            with base.with_suffix(".pfm").open("wb") as f:
                f.write(f"PF\n{hdr.shape[1]} {hdr.shape[0]}\n-1.0\n".encode())
                hdr[::-1].astype("<f4").tofile(f)
    ready=time.perf_counter()
    pending=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for frame in data["frames"]:
            index=frame["index"]
            t=time.perf_counter()
            hdr,ms,stats=gpu.frame(frame,opt,args.pano)
            report["frames"][index]=dict(wallMs=1000*(time.perf_counter()-t),
                  traceMs=ms[0],lightMs=ms[1],resolveMs=ms[2],downloadMs=ms[3],planes=stats)
            pending.append(pool.submit(save,index,frame["ev"],hdr))
            if len(pending)>=5: pending.pop(0).result()
        for task in pending: task.result()
    stop=time.perf_counter()
    report.update(setupSec=ready-start,renderAndSaveSec=stop-ready,totalSec=stop-start)
    write(args.output/f"gpu-{args.first}-{last}.json",report)
    print(report["device"],args.precision,len(report["frames"]),"frames",
          "setup %.3fs, render + save %.3fs"%(ready-start,stop-ready))

if __name__=="__main__": main()
