"""Opt-in OpenCL vs CPU checks. Set PYRO_GPU to a unique device substring."""
import os
import unittest

import numpy as np

from engines.pyro.cli import inject, interpolate
from engines.pyro.physics import SIZE, Projection
from engines.pyro.physics.detail import confine, maccormack
from engines.pyro.physics.opencl import MAC


@unittest.skipUnless(os.environ.get('PYRO_GPU'), 'Set PYRO_GPU to run OpenCL checks')
class GPUChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gpu = MAC(32, os.environ['PYRO_GPU'])

    def setUp(self):
        for a in self.gpu.fields:
            self.gpu.clear(a)

    def test_pressure_outlet(self):
        gpu = self.gpu
        rng = np.random.default_rng(481)
        ref = []
        for i in range(3):
            buf = np.zeros(gpu.pad,'f')
            v = buf[tuple(slice(0,gpu.n+(i==j)) for j in range(3))]
            v[:] = rng.normal(size=v.shape)
            v.swapaxes(i,0)[0] = 0
            if i!=2:
                v.swapaxes(i,0)[-1] = 0
            ref.append(v.astype(float))
            gpu.cl.enqueue_copy(gpu.q,gpu.fields[2+i],buf)
        before,after,_ = gpu.project()
        Projection(gpu.n).apply(ref)
        self.assertLess(after/before,3e-6)
        for i,v in enumerate(ref):
            np.testing.assert_allclose(gpu.read(i+2),v,atol=6.e-6,rtol=0.)

    def test_moving_source(self):
        gpu = self.gpu
        rng = np.random.default_rng(320)
        p = rng.uniform(.3,1.3,(256,3))
        directions = rng.normal(size=p.shape)
        directions /= np.linalg.norm(directions,axis=1,keepdims=True)
        data = (np.array([0.,1.]),np.stack([p,p+.05]),
                np.full((2,len(p)),1./len(p)),np.stack([directions,directions]))
        states = [np.zeros_like(gpu.read(i),dtype=float) for i in range(5)]
        dt,h = .002,SIZE/gpu.n
        proj = Projection(gpu.n)
        for j in range(5):
            t = (j+.5)*dt
            gpu.advance(interpolate(data,t,.76),dt)
            states = [maccormack(q,*states[2:],dt/h,l)
                      for q,l in zip(states,(-1,-1,0,1,2))]
            fuel,heat,*v = states
            inject(data,t,.76,.36,dt,fuel,v,h,4.)
            burnt = fuel*(-np.expm1(-dt*9))
            fuel -= burnt
            heat[:] = heat*np.exp(-dt*4.8)+burnt
            v[2][:,:,1:-1] += 4*dt*(heat[:,:,1:]+heat[:,:,:-1])
            confine(*v,h,dt,6.)
            proj.apply(v)
        for i,q in enumerate(states):
            np.testing.assert_allclose(gpu.read(i),q,atol=5.e-6,rtol=1.e-5)
