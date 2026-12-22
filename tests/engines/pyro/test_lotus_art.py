"""Depth and timing checks for the optional lotus display pass."""
import unittest

import numpy as np

from experiments.pyro.fire_lotus.lotus_art import raster, draw, incandescent, petal_shadow
from experiments.pyro.fire_lotus.lotus_layers_render import camera
from experiments.pyro.fire_lotus.lotus_layers import ring, COUNTS


class LotusArtTests(unittest.TestCase):
    def test_high_resolution_composite(self):
        t = 6.
        mesh = np.concatenate([ring(t,k,spiral=True,spiral_scale=.5) for k in (3,2,1,0)])
        scene = camera(t,'bloom'),mesh,np.cumsum(COUNTS[::-1])
        img = incandescent(np.zeros((1024,1024,3),'f'),143,'bloom',
                           scene=scene,separate=True,size=1024)
        self.assertEqual(img.shape,(1024,1024,3))
        self.assertEqual(img.dtype,np.uint8)
        self.assertGreater(img[256:768,256:768,2].max(),img[0,0,2])

    def test_same_ring_shadow(self):
        coords = np.zeros((60,60,4),np.float32)
        coords[:,:30,1] = 1
        coords[:,30:,1] = 2
        coords[:,30:,0] = .1
        shade = petal_shadow(coords,np.array([0,0,0]))
        self.assertGreater(shade[30,30],shade[30,29])
        self.assertEqual(shade[30,50],0.)
        np.testing.assert_array_equal(petal_shadow(coords,np.array([0,0,1])),0.)
        coords[:,30:,1] = 0
        np.testing.assert_array_equal(petal_shadow(coords,np.array([0,0,0])),0.)

    def test_nearer_surface_and_uv(self):
        patch = np.array([[[0.,0.,1.],[0.,4.,1.]],[[4.,0.,1.],[4.,4.,1.]]])
        near = patch - [0.,0.,1.]
        for layers, label in [([near,patch],1), ([patch,near],2)]:
            z,idx,u,v = raster(np.stack(layers),5).transpose(2,0,1)
            np.testing.assert_array_equal(idx[:4,:4],label)
            np.testing.assert_array_equal(z[:4,:4],0.)
            np.testing.assert_array_equal(idx[4],0.)
            np.testing.assert_allclose(u[:4,2], [.125,.375,.625,.875])
            np.testing.assert_allclose(v[1,:4], [-.75,-.25,.25,.75])

    def test_reproducible_animation(self):
        raw = np.full((320,320,3),.012)
        for render in (draw, incandescent):
            frame = render(raw,144,'zenith')
            np.testing.assert_array_equal(frame,render(raw,144,'zenith'))
            self.assertFalse(np.array_equal(frame,render(raw,145,'zenith')))
        np.testing.assert_array_equal(raw,.012)
