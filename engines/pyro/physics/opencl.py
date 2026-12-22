"""Optional single precision OpenCL MAC solver, power-of-two cubic grids."""
from pathlib import Path
import numpy as np
from . import SIZE

I,F = np.int32,np.float32


class MAC:
    def __init__(self,n,device='NVIDIA'):
        import pyopencl as cl
        if n not in (16,32,64,128,256):
            raise ValueError(n)
        gpu, = [d for p in cl.get_platforms() for d in p.get_devices()
                if d.type & cl.device_type.GPU and device.lower() in d.name.lower()]
        self.name = gpu.name
        self.cl = cl
        ctx = self.ctx = cl.Context([gpu])
        self.q = cl.CommandQueue(ctx)
        self.n,self.h = n,SIZE/n
        self.shape = (n,)*3
        self.pad = (n+1,)*3
        code = Path(__file__).with_name('mac.cl').read_text(encoding='ascii')
        prog = cl.Program(ctx,code).build([f'-DN={n}'])
        self.kernels = {k.function_name:k for k in prog.all_kernels()}
        def alloc(count):
            b = cl.Buffer(ctx,cl.mem_flags.READ_WRITE,4*count)
            self.clear(b)
            return b
        self.fields = [alloc((n+1)**3) for _ in range(5)]
        self.temp = [alloc((n+1)**3) for _ in range(5)]
        self.pred = alloc((n+1)**3)
        self.mass = alloc(4*(n+1)**3)
        self.curls = alloc(4*(n+1)**3)
        self.g,self.tmp = alloc(4*32**3),alloc(4*32**3)
        self.stats = alloc(4)
        self.p,self.b = alloc(n**3),alloc(n**3)
        self.inv = alloc(n**3)
        a = np.arange(n)*np.pi/(2*n)
        xy = -4*np.sin(a)**2
        z = -4*np.sin(a+np.pi/(4*n))**2
        inverse = (2/n)/(xy[:,None,None]+xy[None,:,None]+z)
        cl.enqueue_copy(self.q,self.inv,inverse.astype('f'))
        self.q.finish()

    def clear(self,b):
        self.cl.enqueue_fill_buffer(self.q,b,I(0),0,b.size)

    def launch(self,key,*args,shape=None,local=None):
        self.kernels[key](self.q,shape or self.shape,local,*args)

    def poisson(self):
        n = self.n
        def cosine(buf,mode):
            self.launch('cosine',buf,I(mode),shape=(n**3,),local=(n,))
        def swap(a,b,axis):
            self.launch('swap_axis',a,b,I(axis),local=(16,16,1))
        cosine(self.p,2)
        for axis in (0,1):
            swap(self.p,self.b,axis)
            cosine(self.b,0)
            swap(self.b,self.p,axis)
        self.launch('solve',self.p,self.inv,shape=(n**3,))
        for axis in (1,0):
            swap(self.p,self.b,axis)
            cosine(self.b,1)
            swap(self.b,self.p,axis)
        cosine(self.p,2)

    def project(self):
        v = self.fields[2:]
        self.clear(self.stats)
        self.launch('divergence',*v,self.p,self.stats,I(0),local=(self.n,1,1))
        self.poisson()
        self.launch('gradient',*v,self.p)
        self.launch('divergence',*v,self.p,self.stats,I(1),local=(self.n,1,1))
        m = np.empty(4,'f')
        self.cl.enqueue_copy(self.q,m,self.stats)
        if m.view('uint32')[3] or not np.isfinite(m).all():
            raise FloatingPointError(m)
        return m[0]/self.h,m[1]/self.h,m[2]

    def advance(self,source,dt,rate=.36,confinement=6.,guidance=4.):
        points,weights,target = source
        n,h = self.n,self.h
        def upload(arr):
            return self.cl.Buffer(self.ctx,self.cl.mem_flags.READ_ONLY |
                                  self.cl.mem_flags.COPY_HOST_PTR,hostbuf=np.ascontiguousarray(arr,'f'))
        xyz = upload(np.column_stack((points,weights)))
        mom = upload(np.column_stack((target*weights[:,None],weights)))
        self.clear(self.mass)
        self.clear(self.g)
        for grid,res in ((self.mass,n),(self.g,32)):
            self.launch('splat',xyz,mom,grid,I(res),F(res/SIZE),shape=(len(weights),))
        for stride in (1,32,1024):
            self.launch('smooth32',self.g,self.tmp,I(stride),shape=(32**3,))
            self.tmp,self.g = self.g,self.tmp
        for src,dst,axis in zip(self.fields,self.temp,(-1,-1,0,1,2)):
            for reverse in (0,1):
                self.launch('trace',src,*self.fields[2:],self.pred,dst,F(dt/h),I(axis),I(reverse),
                            shape=self.pad)
        self.temp,self.fields = self.fields,self.temp
        fuel,heat,*v = self.fields
        self.launch('burn',fuel,heat,self.mass,F(rate*dt/h**3),F(dt))
        self.launch('force',*v,heat,self.mass,self.g,F(dt),F(.22/h**2),F(guidance))
        self.launch('curl',*v,self.curls,F(.25/h))
        self.launch('impulse',self.curls,self.mass,F(dt*confinement*h))
        self.launch('apply_force',*v,self.mass)
        return self.project()

    def read(self,idx):
        a = np.empty(self.pad,'f')
        self.cl.enqueue_copy(self.q,a,self.fields[idx])
        return a[tuple(slice(0,self.n+(idx==i+2)) for i in range(3))]
