import unittest

import numpy as np

from engines.pyro.physics import SIZE
from experiments.pyro.fire_lotus.triplet import blossom, quadrature
from experiments.pyro.fire_lotus.triplet_metrics import separation, swirl_speed
from experiments.pyro.fire_lotus.triplet_render import camera
from experiments.pyro.fire_lotus.triplet_gold import filaments, front_camera


class TripletTests(unittest.TestCase):
    def test_rotational_symmetry_and_weights(self):
        for t in (0.,.97,1.72,3.):
            mesh = blossom(t)
            xy = mesh[...,0]+1j*mesh[...,1]-(1+1j)*SIZE/2
            np.testing.assert_allclose(xy[1],xy[0]*np.exp(2j*np.pi/3),atol=1.e-14)
            p,w,d = quadrature(mesh,.55)
            self.assertEqual(p.shape,(17280,3))
            self.assertGreater(p.min(),SIZE/128)
            self.assertLess(p.max(),SIZE-SIZE/128)
            np.testing.assert_allclose(w.reshape(3,-1).sum(1),1/3)
            np.testing.assert_allclose(np.linalg.norm(d,axis=1),1.)
            self.assertTrue((w>0).all())

    def test_fixed_root_and_moving_tips(self):
        a,b = blossom(0.),blossom(2.)
        np.testing.assert_allclose(a[:,0],b[:,0])
        np.testing.assert_allclose(b[0,-1,30],[.8,1.375,.43])
        np.testing.assert_allclose(blossom(3.),b)
        p,w,d = quadrature(b,0.)
        q,v,g = quadrature(b,.55)
        np.testing.assert_array_equal(p,q)
        np.testing.assert_array_equal(w,v)
        self.assertGreater(np.linalg.norm(d-g,axis=1).max(),.1)

    def test_camera(self):
        for frame in (0,35,71):
            for top in (True,False):
                basis,_,_ = camera(frame,top)
                np.testing.assert_allclose(basis.T@basis,np.eye(3),atol=1.e-14)
                # Array coordinates are row down, column right, then ray forward.
                np.testing.assert_allclose(np.cross(basis[:,0],basis[:,1]),-basis[:,2],atol=1.e-14)
                if top:
                    np.testing.assert_allclose(basis,[[0,1,0],[-1,0,0],[0,0,-1]],atol=1.e-14)

    def test_annular_diagnostics(self):
        n = 64
        z = (np.arange(n)+.5)*SIZE/n
        x,y = np.meshgrid(z-SIZE/2,z-SIZE/2,indexing='ij')
        self.assertAlmostEqual(separation(np.ones((n,n,n)),x,y),1.)
        u = np.broadcast_to(-y[:1,:,None],(n+1,n,n))
        v = np.broadcast_to(x[:,:1,None],(n,n+1,n))
        r = np.hypot(x,y)
        expected = r[(r>=.075)&(r<.125)].mean()
        self.assertAlmostEqual(swirl_speed(u,v,x,y,z),expected)

    def test_art_layer(self):
        self.assertFalse(filaments(0.,64).any())
        self.assertFalse(filaments(3.,64).any())
        a = filaments(1.8,64)
        self.assertGreater(a.max(),0.)
        self.assertTrue(np.all(a>=0))
        for i in (0,35,71):
            basis,_,_ = front_camera(i)
            np.testing.assert_allclose(basis.T@basis,np.eye(3),atol=1.e-14)
            self.assertGreater(basis[1,2],0)
            self.assertLess(basis[2,2],0)
