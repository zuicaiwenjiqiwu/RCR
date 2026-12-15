"""Tiled OpenCL launch. FP64, FP32 or mixed (FP32 I/O, FP64 RK4).

GPU is selected by default. An explicit RCR_CL_DEVICE=cpu may be used for
portable kernel validation, never as evidence of accelerator performance.
"""
from functools import lru_cache
import os
from pathlib import Path
import numpy as np


@lru_cache(maxsize=6)
def _runtime(precision, selector, match=""):
    import pyopencl as cl
    if precision not in {"fp64", "mixed", "fp32"}:
        raise ValueError("unsupported precision")
    if selector not in {"cpu", "gpu"}:
        raise ValueError("RCR_CL_DEVICE must be cpu or gpu")
    dtype = cl.device_type.CPU if selector == "cpu" else cl.device_type.GPU
    devices = [d for p in cl.get_platforms() for d in p.get_devices(dtype)
               if match.casefold() in d.name.casefold()]
    if len(devices) != 1:
        raise RuntimeError(f"Need exactly one visible OpenCL {selector}, got {len(devices)}; set RCR_CL_MATCH to a unique allocated device name")
    dev = devices[0]
    if precision != "fp32" and "cl_khr_fp64" not in dev.extensions.split():
        raise RuntimeError("OpenCL device lacks cl_khr_fp64")
    ctx = cl.Context([dev])
    q = cl.CommandQueue(ctx, properties=cl.command_queue_properties.PROFILING_ENABLE)
    flags = [f"-DUSE_FP64={int(precision!='fp32')}", f"-DSTORAGE_FP32={int(precision!='fp64')}"]
    if precision == "fp32":
        flags.append("-cl-single-precision-constant")
    src = Path(__file__).with_name("ks.cl").read_text(encoding="utf-8")
    program = cl.Program(ctx, src).build(options=flags)
    return cl, dev, q, cl.Kernel(program, "trace")


def integrate(state, directions, precision="fp64", *, sky_radius=80., max_steps=1200,
              step=.08, past_limit=200., tile_rays=65536, **sky_options):
    from engines.kerr_infall.physics import sky_rgb, radius, safety_radius
    from engines.kerr_infall.physics.rays import launch
    selector = os.getenv("RCR_CL_DEVICE", "gpu").lower()
    cl, dev, q, kernel = _runtime(precision, selector, os.getenv("RCR_CL_MATCH", ""))
    real = np.float32 if precision == "fp32" else np.float64
    storage = np.float64 if precision == "fp64" else np.float32
    camera = np.ascontiguousarray([state["position"], *state["tetrad"]], dtype=real)
    d = np.ascontiguousarray(directions, dtype=storage)
    a = float(state["spin"])
    if (d.shape[-1] != 3 or not d.size or not np.isfinite(d).all() or
            not np.all(np.linalg.norm(d, axis=-1)>0) or camera.shape != (5,4) or
            not np.isfinite(camera).all() or not abs(a) < 1 or
            not (2 < sky_radius and 0 < past_limit and 0 < step <= .25 and
                 1 <= max_steps <= 1_000_000 and 1 <= tile_rays <= 1_048_576)):
        raise ValueError("bad camera, directions or integration controls")
    if not (safety_radius(a) < radius(camera[0], a) < sky_radius and
            np.isfinite([sky_radius, step, past_limit]).all()):
        raise ValueError("outside valid physical domain")
    if not np.allclose(np.linalg.norm(d, axis=-1), 1, rtol=0, atol=1.e-5):
        raise ValueError("unit vectors required")
    launch(state, d.reshape(-1, 3)[:1])  # verify camera orthogonality once
    shape = d.shape[:-1]
    rays = d.reshape(-1, 3)
    n = len(rays)
    cap = min(n, tile_rays)
    sizes = [camera.nbytes, cap*3*d.itemsize, cap*6*d.itemsize, cap*12]
    if max(sizes)>dev.max_mem_alloc_size or sum(sizes)>.5*dev.global_mem_size:
        raise MemoryError("shrink tile_rays for the selected device")
    mf = cl.mem_flags
    cam = cl.Buffer(q.context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=camera)
    src = cl.Buffer(q.context, mf.READ_ONLY, sizes[1])
    out = cl.Buffer(q.context, mf.WRITE_ONLY, sizes[2])
    stats = cl.Buffer(q.context, mf.WRITE_ONLY, sizes[3])
    result = np.empty((n, 6), storage)
    meta = np.empty((n, 3), np.int32)
    ns = 0
    for start in range(0, n, cap):
        tile = slice(start, min(start + cap, n))
        cl.enqueue_copy(q, src, rays[tile], is_blocking=False)
        event = kernel(q, (tile.stop-start,), None, cam, src, out, stats, real(a),
                       real(sky_radius), real(past_limit), real(step), np.int32(max_steps))
        cl.enqueue_copy(q, result[tile], out, is_blocking=False)
        cl.enqueue_copy(q, meta[tile], stats)
        ns += event.profile.end-event.profile.start
    direction = result[:, :3].reshape(shape+(3,))
    shift = result[:, 3].reshape(shape)
    status = meta[:, 0].astype(np.uint8).reshape(shape)
    rgb = sky_rgb(direction, shift, status, **sky_options)
    return dict(direction=direction, shift=shift, status=status, steps=meta[:,1].reshape(shape),
                rgb=rgb, null_defect=result[:,4].reshape(shape), lz_error=result[:,5].reshape(shape),
                past_horizon_guard=meta[:,2].astype(bool).reshape(shape), opencl=dict(device=dev.name, device_type=selector, driver=dev.driver_version,
                precision=precision, buffer_bytes=sum(sizes), kernel_s=ns*1.e-9))
