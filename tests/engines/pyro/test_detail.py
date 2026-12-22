"""Independent diagnostics for the optional flame controls."""
import unittest

import numpy as np

from engines.pyro.physics import SIZE, Projection, transport
from engines.pyro.physics.detail import confine, guide, maccormack
from experiments.pyro.fire_lotus.detail_render import integrate


def faces(n):
    return [np.zeros(tuple(n+(i==j) for j in range(3))) for i in range(3)]


class DetailTests(unittest.TestCase):
    def test_camera_slab(self):
        a = np.ones((16,16,16))
        # With 56 steps the 1.6 m slab spans exactly 32 midpoint samples.
        for steps in (56,112):
            image = integrate(a,a,.1,np.eye(3),np.full(3,.8),1.,8,steps)
            np.testing.assert_allclose(image[:,:,2],-np.expm1(-2.8*SIZE)/2.8,
                                       rtol=1.e-13,atol=0.)

    def test_bounded_translation(self):
        n = 32
        u,v,w = faces(n)
        u.fill(1.)
        x = np.arange(n)
        profile = np.exp(-((x-12)/3)**2)
        a = np.broadcast_to(profile[:,None,None],(n,n,n)).copy()
        coarse = a.copy()
        for _ in range(10):
            a = maccormack(a,u,v,w,.4,-1)
            coarse = transport(coarse,u,v,w,.4,-1)
        exact = np.exp(-((x-16)/3)**2)
        self.assertLess(np.linalg.norm(a[:,8,8]-exact),np.linalg.norm(coarse[:,8,8]-exact))
        self.assertGreaterEqual(a.min(),0.)
        self.assertLessEqual(a.max(),1.)

    def test_staggered_translation(self):
        n = 12
        flow = faces(n)
        for axis,face in enumerate(flow):
            face.fill(1.)
            a = np.zeros_like(face)
            a[4,4,4] = 1.
            actual = maccormack(a,*flow,1.,axis)
            np.testing.assert_array_equal(actual,np.roll(a,1,axis=axis))
            face.fill(0.)

    def test_open_top(self):
        flow = faces(8)
        flow[2].fill(-1.)
        a = np.ones((8,8,8))
        out = maccormack(a,*flow,.8,-1)
        np.testing.assert_array_equal(out[:,:,-1],0.)
        np.testing.assert_array_equal(out[:,:,:-1],1.)

    def test_uniform_curl_and_shear(self):
        n = 16
        u,v,w = faces(n)
        u[:] = np.arange(n)[None,:,None]
        previous = u.copy()
        confine(u,v,w,1.,.1,2.)
        np.testing.assert_array_equal(u,previous)
        # u=y^2 gives omega_z=-2y and grad |omega| parallel to +y.
        u[:] = previous**2
        confine(u,v,w,1.,.1,2.)
        self.assertAlmostEqual(u[8,8,8],64.-3.2)
        self.assertFalse(v.any() or w.any())

    def test_guide_support_and_projection(self):
        vel = faces(32)
        points = np.array([[.8,.8,.8]])
        weights = np.ones(1)
        target = np.array([[1.,0.,0.]])
        guide(vel,points,weights,target,.05,4.)
        self.assertEqual(vel[0][2,16,16],0.)
        self.assertAlmostEqual(vel[0][16,16,16],1.-np.exp(-.2))
        self.assertFalse(vel[1].any() or vel[2].any())
        pre,post = Projection(32).apply(vel)
        self.assertLess(post,1.e-12*pre)
        self.assertGreater(vel[0][16,16,16],0.)

    def test_constant_flow(self):
        flow = faces(11)
        for i,component in enumerate(flow):
            component.fill(.1*(i+1))
        confine(*flow,SIZE/11,.01,6.)
        for i,component in enumerate(flow):
            np.testing.assert_allclose(component,.1*(i+1),atol=1.e-15,rtol=0.)
