"""OpenCL device and reusable frame buffers. No silent CPU fallback."""
from pathlib import Path
import os,sys,json,subprocess,time,hashlib
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/"runtime/ocl"))
os.environ.setdefault("PYOPENCL_NO_CACHE","1")
import numpy as np
import pyopencl as cl

def plan(seq,cfg,first,last):
    if not (0<=first<=last): raise ValueError("frame range")
    return json.loads(subprocess.check_output(["node",str(ROOT/"engines/kerr/backends/opencl/gpu-plan.js"),
                        str(seq),str(cfg),str(first),str(last)]))

def devices():
    return [d for p in cl.get_platforms() for d in p.get_devices(cl.device_type.GPU)]

class GPU:
    def __init__(self,lut,precision="fp64",device="NVIDIA",group=64):
        candidates=[d for d in devices() if device.lower() in d.name.lower()]
        if not candidates: raise ValueError("GPU not found: "+device)
        self.dev=candidates[0]
        if precision not in ("fp32","fp64"): raise ValueError("precision")
        self.dtype=np.float64 if precision=="fp64" else np.float32
        self.group=group
        self.ctx=cl.Context([self.dev])
        self.q=cl.CommandQueue(self.ctx,properties=cl.command_queue_properties.PROFILING_ENABLE)
        src="\n".join((ROOT/"engines/kerr/backends/opencl"/file).read_text() for file in ("kerr.cl","light.cl"))
        flags=["-DDOUBLE=1"] if precision=="fp64" else ["-cl-single-precision-constant"]
        # NVIDIA's OpenCL front end may recompile source on every process.
        # Restrict binary reuse to the exact device, driver, source and options.
        key=json.dumps([self.dev.name,self.dev.driver_version,self.dev.version,flags,src])
        cache=ROOT/"runtime/gpu-cache"/(hashlib.sha256(key.encode()).hexdigest()+".bin")
        cache.parent.mkdir(parents=True,exist_ok=True)
        try:
            self.program=cl.Program(self.ctx,[self.dev],[cache.read_bytes()]).build()
            self.cache_hit=True
        except (OSError,cl.Error):
            self.program=cl.Program(self.ctx,src).build(options=flags)
            tmp=cache.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_bytes(self.program.binaries[0])
            tmp.replace(cache)
            self.cache_hit=False
        self.primary,self.lighting,self.resolve=[cl.Kernel(self.program,k) for k in ("primary","lighting","resolve")]
        mf=cl.mem_flags
        self.lut=cl.Buffer(self.ctx,mf.READ_ONLY|mf.COPY_HOST_PTR,hostbuf=np.asarray(lut,dtype=self.dtype))
        self.params=cl.Buffer(self.ctx,mf.READ_ONLY,32*self.dtype().itemsize)
        self.stats=cl.Buffer(self.ctx,mf.READ_WRITE,24)
        self.capacity=0

    def reserve(self,n):
        if n<=self.capacity: return
        sizes=[n*8*self.dtype().itemsize,n*4*self.dtype().itemsize,n*12]
        if max(sizes)>self.dev.max_mem_alloc_size or sum(sizes)>.5*self.dev.global_mem_size:
            raise ValueError("GPU frame exceeds allocation budget")
        self.hits,self.pilot,self.rgb=[cl.Buffer(self.ctx,cl.mem_flags.READ_WRITE,size) for size in sizes]
        self.capacity=n

    def run(self,p,level=1,pano=False,diagnostics=False):
        w,h=(p["envWidth"],p["envWidth"]//2) if pano else (p["width"],p["height"])
        if level not in [0,1,2] or min(w,h)<1 or (pano and w%2): raise ValueError("settings")
        n=w*h
        self.reserve(n)
        q=self.q
        g=self.group
        launch=(q,((n+g-1)//g*g,),(g,))
        params=np.asarray(p["p"],dtype=self.dtype)
        if params.shape!=(32,): raise ValueError("lens parameters")
        cl.enqueue_copy(q,self.params,params,is_blocking=False)
        cl.enqueue_fill_buffer(q,self.stats,np.uint32(0),0,24)
        dims=(np.int32(w),np.int32(h),np.int32(pano))
        trace=self.primary(*launch,self.params,*dims,self.hits)
        light=self.lighting(*launch,self.params,self.lut,np.int32(n),self.hits,self.pilot)
        aa=self.resolve(*launch,self.params,self.lut,*dims,np.int32(1<<level),
                        self.hits,self.pilot,self.rgb,self.stats)
        image=np.empty((h,w,3),np.float32)
        counts=np.empty(6,np.uint32)
        transfer=cl.enqueue_copy(q,image,self.rgb,is_blocking=False)
        cl.enqueue_copy(q,counts,self.stats)
        stats=dict(zip(("shadow","sky","disk","error","retries","refined"),map(int,counts)))
        stats["samples"]=n+stats["refined"]*(4**level)
        if stats["error"] or not np.isfinite(image).all(): raise RuntimeError(stats)
        events=[trace,light,aa,transfer]
        ms=[(e.profile.end-e.profile.start)*1e-6 for e in events]
        hits=None
        if diagnostics:
            hits=np.empty((h,w,8),self.dtype)
            cl.enqueue_copy(q,hits,self.hits)
        return image,stats,ms,hits

    def frame(self,f,opt,pano=False):
        hdr=0
        timings=np.zeros(4)
        results=[]
        for p in f["planes"]:
            image,stats,ms,_=self.run(p,opt.get("envLevel" if pano else "level",0 if pano else 1),pano)
            hdr+=image/len(f["planes"])
            timings+=ms
            results.append(stats)
        return hdr,timings,results
