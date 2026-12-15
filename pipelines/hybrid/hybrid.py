"""Build linear plates, render premultiplied Cycles passes, then integrate the shutter."""
if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import argparse, hashlib, json, os, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
os.environ["OPENCV_IO_ENABLE_OPENEXR"]="1"
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
TOOLS=ROOT/"pipelines/hybrid"

def read(path):
    return json.loads(path.read_text(encoding="utf8"))

def write(path, obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2),encoding="utf8")
    tmp.replace(path)

def digest(paths):
    h=hashlib.sha256()
    for path in paths:
        h.update(path.name.encode())
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()

def image(path, pixels):
    if not np.isfinite(pixels).all() or not cv2.imwrite(str(path),pixels):
        raise ValueError(f"invalid output {path}")

def prepare(job):
    folder=Path(job["folder"])
    folder.mkdir(parents=True,exist_ok=True)
    subprocess.run(["node",str(TOOLS/"plates.js"),job["input"],job["config"],str(folder),str(job["index"])],check=True)
    meta=read(folder/"plates.json")
    for j,p in enumerate(meta["planes"]):
        for name,w,h in [("env",p["envWidth"],p["envWidth"]//2),("bg",p["width"],p["height"])]:
            raw=folder/f"{name}{j}.rgb"
            rgb=np.fromfile(raw,np.float32).reshape(h,w,3)
            image(raw.with_suffix(".exr"),rgb[:,:,::-1])
            raw.unlink()
    return job

def prepare_gpu(job,gpu,frame,opt,fps):
    """Use the same observer for both direct rays and incident illumination."""
    folder=Path(job["folder"])
    folder.mkdir(parents=True,exist_ok=True)
    planes=[]
    for j,p in enumerate(frame["planes"]):
        bg,background,_,_=gpu.run(p,opt.get("level",1))
        env,sky,_,_=gpu.run(p,opt.get("envLevel",0),True)
        image(folder/f"env{j}.exr",env[:,:,::-1])
        image(folder/f"bg{j}.exr",bg[:,:,::-1])
        h,w=env.shape[:2]
        weights=-np.diff(np.cos(np.linspace(0,np.pi,h+1)))/(2*w)
        mean=weights @ env.sum(axis=1,dtype=np.float64)
        planes.append(dict(p,mean=mean.tolist(),skyStats=sky,backgroundStats=background))
    write(folder/"plates.json",dict(index=job["index"],fps=fps,planes=planes,device=gpu.dev.name))

def over(bg,fg):
    if fg.shape!=(*bg.shape[:2],4) or not np.isfinite(fg).all():
        raise ValueError("invalid Cycles RGBA")
    return fg[:,:,:3]+bg*(1-np.clip(fg[:,:,3:4],0,1))

def display(linear,gain,bloom):
    light=np.maximum(0,linear*gain)
    if bloom:
        bright=np.maximum(light-1,0)
        for scale in [.005,.025]:
            light=light+.5*bloom*cv2.GaussianBlur(bright,(0,0),light.shape[1]*scale)
    x=light/(1+light)
    return np.rint(255*np.where(x<=.0031308,12.92*x,1.055*x**(1/2.4)-.055)).astype(np.uint8)

def composite(job,settings):
    folder=Path(job["folder"])
    meta=read(folder/"plates.json")
    hdr=0
    files=[folder/"plates.json"]
    for j,p in enumerate(meta["planes"]):
        bg,fg,env=[folder/f"{name}{j}.exr" for name in ("bg","fg","env")]
        back=cv2.imread(str(bg),-1)
        front=cv2.imread(str(fg),-1)
        if back is None or front is None: raise RuntimeError("missing pass")
        hdr=hdr+over(back,front)*2**p["ev"]/len(meta["planes"])
        files.extend([bg,fg,env])
    result=folder/"combined.exr"
    preview=folder.parent/(folder.name+".png")
    image(result,hdr)
    image(preview,display(hdr,2**settings.get("exposureEV",0),settings.get("bloom",0)))
    files.extend([result,preview])
    write(folder/"done.json",{"key":job["key"],"files":[str(x.relative_to(folder.parent)) for x in files],
                               "sha256":digest(files),"max":float(hdr.max())})

def cached(job):
    folder=Path(job["folder"])
    try:
        record=read(folder/"done.json")
        return record["key"]==job["key"] and record["sha256"]==digest([folder.parent/x for x in record["files"]])
    except (OSError,KeyError,ValueError):
        return False

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("sequence",type=Path)
    ap.add_argument("config",type=Path)
    ap.add_argument("output",type=Path)
    ap.add_argument("first",type=int)
    ap.add_argument("last",type=int,nargs="?")
    ap.add_argument("--blender",type=Path,default=ROOT/"runtime/blender-4.5.17-windows-x64/blender.exe")
    ap.add_argument("--workers",type=int,default=4)
    ap.add_argument("--save-scene",action="store_true")
    ap.add_argument("--video",action="store_true")
    ap.add_argument("--gpu",choices=["fp32","fp64"],help="OpenCL RCR plates (Cycles remains on CPU)")
    ap.add_argument("--device",default="NVIDIA")
    a=ap.parse_args()
    last=a.last if a.last is not None else a.first
    out=a.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    settings=read(a.config)
    seq=read(a.sequence)
    if a.gpu and any(k in settings for k in ("skyTint","skyBand")):
        ap.error("skyTint and skyBand currently require the CPU plate backend")
    if not 0<=a.first<=last<len(seq["frames"]) or not 1<=a.workers<=16: ap.error("range/workers")
    if not a.blender.is_file(): ap.error("set --blender to blender.exe")
    assets=[]
    if settings.get("asset"):
        asset=(a.config.parent/settings["asset"]).resolve()
        settings["asset"]=str(asset)
        assets.append(asset)
    os.environ["BLENDER_USER_RESOURCES"]=str(out/"blender-resources")
    key=digest([a.sequence,a.config,a.blender,*assets,Path(__file__),TOOLS/"plates.js",ROOT/"pipelines/blender/cycles.py",
                *sorted((ROOT/"engines/kerr").rglob("*.js"))])
    if a.gpu:
        from engines.kerr.backends.opencl.gpu import GPU,plan
        data=plan(a.sequence,a.config,a.first,last)
        gpu=GPU(data["lut"],a.gpu,a.device,32 if a.gpu=="fp32" and a.device=="NVIDIA" else 64)
        key+=digest([ROOT/"engines/kerr/backends/opencl/gpu.py",ROOT/"engines/kerr/backends/opencl/gpu-plan.js",*sorted((ROOT/"engines/kerr/backends/opencl").glob("*.cl"))])
        key+=a.gpu+gpu.dev.name+gpu.dev.driver_version
    jobs=[]
    for i in range(a.first,last+1):
        job=dict(folder=str(out/f"{i:04}"),index=i,key=key+str(i),input=str(a.sequence.resolve()),
                 config=str(a.config.resolve()),save=a.save_scene and i==a.first)
        if job["save"] or not cached(job): jobs.append(job)
    print(len(jobs),"to render,",last-a.first+1-len(jobs),"cached",flush=True)
    for offset in range(0,len(jobs),24):
        batch=jobs[offset:offset+24]
        if a.gpu:
            for job in batch:
                prepare_gpu(job,gpu,data["frames"][job["index"]-a.first],settings,data["fps"])
        else:
            with ThreadPoolExecutor(max_workers=a.workers) as pool:
                list(pool.map(prepare,batch))
        manifest=out/"batch.json"
        write(manifest,dict(jobs=batch,settings=settings))
        with (out/"cycles.log").open("w") as log:
            subprocess.run([str(a.blender),"-b","--factory-startup","--disable-autoexec","--python-exit-code","1",
                            "-P",str(ROOT/"pipelines/blender/cycles.py"),"--",str(manifest)],stdout=log,stderr=subprocess.STDOUT,check=True)
        for job in batch: composite(job,settings)
        print("completed through",batch[-1]["index"],flush=True)
    if a.video:
        h,w=cv2.imread(str(out/f"{a.first:04}.png")).shape[:2]
        if h%2 or w%2: raise ValueError("MP4 requires even dimensions")
        path=out/f"clip-{a.first}-{last}.mp4"
        video=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"mp4v"),seq["fps"],(w,h))
        if not video.isOpened(): raise RuntimeError("no mp4v encoder")
        for i in range(a.first,last+1):
            frame=cv2.imread(str(out/f"{i:04}.png"))
            if frame.shape[:2]!=(h,w): raise ValueError("size change")
            video.write(frame)
        video.release()
        check=cv2.VideoCapture(str(path))
        count=0
        while check.read()[0]: count+=1
        check.release()
        if count!=last-a.first+1: raise RuntimeError("video frame count")

if __name__=="__main__":
    main()
