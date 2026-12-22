"""Optional GPU implementation of detail_render.integrate (FP32)."""
from pathlib import Path

import numpy as np


class Projector:
    def __init__(self, device):
        import pyopencl as cl
        gpu, = [d for p in cl.get_platforms() for d in p.get_devices()
                if d.type & cl.device_type.GPU and device.lower() in d.name.lower()]
        self.name = gpu.name
        self.ctx = cl.Context([gpu])
        self.queue = cl.CommandQueue(self.ctx)
        src = Path(__file__).with_suffix('.cl').read_text(encoding='utf8')
        self.kernel = cl.Program(self.ctx,src).build().project
        print('OpenCL FP32:',self.name,flush=True)

    def __call__(self,heat,emission,h,basis,centre,span,pixels,steps):
        import pyopencl as cl
        flags = cl.mem_flags
        def upload(a):
            return cl.Buffer(self.ctx,flags.READ_ONLY | flags.COPY_HOST_PTR,
                             hostbuf=np.ascontiguousarray(a,dtype='f'))
        volume = upload(np.stack([heat,emission],axis=-1))
        cam = upload(np.r_[basis.ravel(),centre,span,h])
        result = np.empty((pixels,pixels,3),np.float32)
        out = cl.Buffer(self.ctx,flags.WRITE_ONLY,result.nbytes)
        self.kernel(self.queue,(pixels,pixels),None,volume,cam,np.int32(len(heat)),
                    np.int32(steps),out)
        cl.enqueue_copy(self.queue,result,out).wait()
        return result
