"""Explicit OpenCL E33 trace: fixed V1/wide ADM window; no fallback or capture."""
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np

from ...physics.candidates import Candidate
from ...physics.orbit import EARLIEST, blend


@lru_cache(maxsize=8)
def runtime(device_type, match, precision, derivative="central"):
    import pyopencl as cl
    devices = [d for p in cl.get_platforms() for d in p.get_devices()
               if d.type & getattr(cl.device_type, device_type.upper())
               and match.casefold() in d.name.casefold()]
    if len(devices) != 1:
        raise RuntimeError(f"Expected one matching OpenCL {device_type}, found {len(devices)}")
    dev, = devices
    if precision != "fp32" and "cl_khr_fp64" not in dev.extensions.split():
        raise RuntimeError("Selected OpenCL device does not provide FP64")
    ctx = cl.Context([dev])
    q = cl.CommandQueue(ctx, properties=cl.command_queue_properties.PROFILING_ENABLE)
    source = Path(__file__).with_suffix(".cl").read_text(encoding="utf-8")
    if derivative == "analytic":
        source += "\n" + Path(__file__).with_name("analytic.cl").read_text(encoding="utf-8")
    program = cl.Program(ctx, source)
    flags = [f"-DFP64={int(precision != 'fp32')}", f"-DMIXED={int(precision == 'mixed')}",
             f"-DANALYTIC={int(derivative == 'analytic')}"]
    if precision == "fp32":
        flags.append("-cl-single-precision-constant")
    return cl, dev, q, cl.Kernel(program.build(options=flags), "trace")


def orbit_table(model, time, step, n):
    """Pack mass, spin length, center and beta of each boosted KS term."""
    if type(model) is not Candidate or model.model != "adm":
        raise ValueError("E33 supports only Candidate(model='adm'); not metric corrections or arbitrary views")
    o = model.orbit
    af = o.mf * o.chi
    packed = np.zeros((2*n+1, 2, 8))
    for j in range(2*n+1):
        t = time - j*step/2
        if t >= o.common+model.end:
            packed[j, 0, :2] = o.mf, af
            continue
        bodies = o.bodies(t)
        if len(bodies) not in (1, 2):
            raise ValueError("Unexpected number of Kerr-Schild sources")
        w = blend((t-o.common-model.start)/(model.end-model.start))
        for i,(m,a,x,v) in enumerate(bodies):
            packed[j,i] = [m+w*(o.mf/len(bodies)-m),a+w*(af-a), *((1-w)*x), *((1-w)*v)]
    return packed


def trace(model, time, state, *, budget=160., step=.25, radius=13.,
          device_type="gpu", match="", precision="fp64", tile_rays=65536, derivative="central", stencil=1.e-4):
    """Trace externally launched [xyz,q,L] batches; all dynamics after launch are on device.

    Finite-sphere frequency diagnostics are evaluated once on the host at the
    interpolated endpoint. Device time excludes copies, compilation and setup.
    """
    start = perf_counter()
    if not np.isfinite(stencil) or stencil<=0:
        raise ValueError("Expected a finite positive central stencil spacing")
    if derivative not in {"central", "analytic"}:
        raise ValueError("Unsupported spatial derivative")
    if precision not in {"fp64", "fp32", "mixed"} or device_type not in {"gpu", "cpu"}:
        raise ValueError("Choose explicit device type and precision")
    y = np.asarray(state, dtype=float)
    if (y.ndim < 2 or y.shape[-1] != 7 or not y.size or not np.isfinite(y).all()
        or not np.isfinite([time,budget,step,radius]).all() or time < EARLIEST
        or not (0 < step <= budget and radius > 0)
        or budget/step > 100000 or abs(round(budget/step)-budget/step) > 1.e-9
        or not (np.linalg.norm(y[..., :3],axis=-1) < radius).all()
        or not np.allclose(np.linalg.norm(y[..., 3:6],axis=-1),1,atol=1e-7,rtol=0)
        or not isinstance(tile_rays,int) or not 1 <= tile_rays <= 1048576):
        raise ValueError("Invalid normalized covectors or integration controls")
    shape = y.shape[:-1]
    n_requested=round(budget/step)
    n=min(n_requested, int(np.floor((time-EARLIEST)/step)))
    real=np.float32 if precision=="fp32" else np.float64
    storage=np.float64 if precision=="fp64" else np.float32
    table=orbit_table(model,time,step,n).astype(real)
    src=np.ascontiguousarray(y.reshape(-1,7),dtype=real)
    num=len(src)
    cap=min(num,tile_rays)
    sizes=(table.nbytes,cap*7*src.itemsize,cap*10*np.dtype(storage).itemsize,cap*4)
    cl,dev,q,kernel=runtime(device_type, match, precision, derivative)
    if max(sizes)>dev.max_mem_alloc_size or sum(sizes)>dev.global_mem_size//2:
        raise MemoryError("Shrink tile_rays or integration time table")
    setup_s=perf_counter()-start
    mf=cl.mem_flags
    tb=cl.Buffer(q.context,mf.READ_ONLY|mf.COPY_HOST_PTR,hostbuf=table)
    ib=cl.Buffer(q.context,mf.READ_ONLY,sizes[1])
    ob=cl.Buffer(q.context,mf.WRITE_ONLY,sizes[2])
    sb=cl.Buffer(q.context,mf.WRITE_ONLY,sizes[3])
    result=np.empty((num,10),dtype=storage)
    status=np.empty(num,dtype=np.int32)
    ns=0
    for i in range(0,num,cap):
        sl=slice(i,min(i+cap,num))
        cl.enqueue_copy(q,ib,src[sl],is_blocking=False)
        event=kernel(q,(sl.stop-i,),None,tb,ib,ob,sb,np.int32(n),
                     np.int32(n<n_requested),real(step),real(stencil),real(radius))
        cl.enqueue_copy(q,result[sl],ob,is_blocking=False)
        cl.enqueue_copy(q,status[sl],sb,is_blocking=True)
        ns+=event.profile.end-event.profile.start
    result=result.astype(float,copy=False)
    frequency=np.full(num,np.nan)
    for i in np.flatnonzero(status==1):
        try:
            g=model.metric(time-result[i,7],result[i,:3])
            p=result[i,3:6]
            en2=p @ np.linalg.solve(g[1:,1:],p)
            if en2<=0 or not np.isfinite(en2):
                raise ValueError("Invalid terminal Eulerian energy")
        except (ValueError,np.linalg.LinAlgError):
            status[i]=4
            continue
        log_en=result[i,6]+.5*np.log(en2)
        result[i,8]=log_en
        with np.errstate(over="ignore",under="ignore"):
            f=np.exp(-log_en)
        if np.isfinite(f) and f>0:
            frequency[i]=f
    return dict(state=result[:,:7].reshape((*shape,7)),elapsed=result[:,7].reshape(shape),
                status=status.reshape(shape),log_energy=result[:,8].reshape(shape),
                frequency=frequency.reshape(shape),peak_q_drift=result[:,9].reshape(shape),
                opencl=dict(device=dev.name.strip(),vendor=dev.vendor,driver=dev.driver_version,
                            device_type=device_type,precision=precision,derivative=derivative,
                            output_bytes=num*10*np.dtype(storage).itemsize,buffer_bytes=sum(sizes),
                            kernel_s=ns*1.e-9,setup_s=setup_s,wall_s=perf_counter()-start))
