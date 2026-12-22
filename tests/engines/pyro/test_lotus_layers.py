"""Geometry and ignition checks for the four-ring study."""
import unittest

import numpy as np

from experiments.pyro.fire_lotus.lotus_layers import (
    COUNTS, RADII, STARTS, phase, rates, ring,
)
from experiments.pyro.fire_lotus.lotus_layers_render import camera, VIEWS


class LayerTests(unittest.TestCase):
    def test_half_spiral_preserves_sections(self):
        for t in (0.,*STARTS,4.7,7.):
            for k,n in enumerate(COUNTS):
                full = ring(t,k,spiral=True)
                half = ring(t,k,spiral=True,spiral_scale=.5)
                np.testing.assert_array_equal(half[...,2],full[...,2])
                # Compare every transverse section to a rigid rotation by half
                # the signed deflection of its midpoint from its radial axis.
                axis = np.pi/2+np.arange(n)[:,None]*2*np.pi/n
                xy = full[...,0]-.8+1j*(full[...,1]-.8)
                angle = np.angle(xy[:,:,24]*np.exp(-1j*axis))
                expected = xy*np.exp(-.5j*angle[...,None])
                actual = half[...,0]-.8+1j*(half[...,1]-.8)
                np.testing.assert_allclose(actual,expected,atol=2e-14,rtol=0.)

    def test_spiral_preserves_radial_timing_and_height(self):
        for k in range(len(COUNTS)):
            for t in (0.,*STARTS,4.7,7.):
                flat = ring(t,k)
                swept = ring(t,k,spiral=True)
                np.testing.assert_array_equal(flat[...,2],swept[...,2])
                radius = lambda p: np.linalg.norm(p[...,:2]-.8,axis=-1)
                np.testing.assert_allclose(radius(flat),radius(swept),atol=1e-14)

    def test_every_petal_sweeps_counterclockwise(self):
        leads = []
        for k in range(len(COUNTS)):
            p = ring(7.,k,spiral=True)[:,:,24,:2]-.8
            theta = np.unwrap(np.arctan2(p[...,1],p[...,0]),axis=1)
            self.assertTrue(np.all(np.diff(theta,axis=1)>0))
            leads.append(theta[0,-1])
        self.assertTrue(np.all(np.diff(leads)>0))

    def test_tip_travel_and_release(self):
        def tips(t,k):
            p = ring(t,k)[...,-1,24,:2] - .8
            return np.linalg.norm(p,axis=-1)

        self.assertEqual(COUNTS,(3,6,9,12))
        for k in range(4):
            begin,end = tips(0,k),tips(7,k)
            np.testing.assert_allclose(end,RADII[k])
            self.assertEqual(len(end),COUNTS[k])
            self.assertEqual(phase(7,k),1.)
            if k:
                t = STARTS[k-1]
                self.assertEqual(phase(t,k-1),0.)
                np.testing.assert_allclose((tips(t,k)-begin)/(end-begin),.70)

    def test_sources(self):
        np.testing.assert_allclose(rates(0),[.008,0.,0.,0.,0.])
        np.testing.assert_allclose(rates(7),[.008,.042,.082,.122,.164])
        for k in range(4):
            self.assertGreater(rates(STARTS[k])[k+1],0.)

    def test_framing(self):
        for t in np.linspace(0,7,29):
            mesh = np.concatenate([ring(t,k,spiral=s,spiral_scale=scale)
                                   for s,scale in ((False,1.),(True,1.),(True,.5))
                                   for k in range(4)])
            for view in VIEWS:
                basis,origin,span = camera(t,view)
                np.testing.assert_allclose(basis.T@basis,np.eye(3),atol=1e-14)
                uv = (mesh-origin)@basis[:,:2]
                self.assertLess(np.abs(uv).max(),span/2)
