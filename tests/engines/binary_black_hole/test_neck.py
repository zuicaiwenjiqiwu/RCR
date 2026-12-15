import unittest

import numpy as np

from engines.binary_black_hole.physics.orbit import Orbit
from experiments.binary_black_hole.horizons.run import SAMPLE
from experiments.binary_black_hole.neck.anisotropy import Axial
from experiments.binary_black_hole.neck.patch import active_band, coords, nested, prolong
from experiments.binary_black_hole.neck.control import plane, reference
from engines.binary_black_hole.physics.metric import FLAT


class NeckTest(unittest.TestCase):
    def test_null_plane_on_nested_grid(self):
        axis = np.linspace(-4.,4.,20)
        grid = coords([axis]*3)
        times = np.array([1., .97, .92, .88])
        parent = [grid[...,0]+1-t for t in times]
        def flat(t, x):
            return np.broadcast_to(FLAT, x.shape[:-1]+(4,4))
        for f, row in nested(flat,axis,1.,.88,np.zeros(3),times,parent,2,3):
            exact = (np.arange(-6,6)+.5)*row["dx"] + 1-row["t"]
            self.assertLess(np.max(np.abs(f-exact[:,None,None])), 5.e-4)
            self.assertLessEqual(row["peak_cfl"],.6800001)

    def test_guardrails(self):
        with self.assertRaises(ValueError):
            prolong(np.arange(4),np.zeros((4,)*3),np.array([[4.,1.,1.]]))
        with self.assertRaises(ValueError):
            active_band(np.ones((6,)*3),5)
        x = np.arange(-10,10,dtype=float)
        np.testing.assert_array_equal(active_band(x,5), (x>=-5)&(x<5))

    def test_matched_outgoing_ray(self):
        ref = reference()
        # A tiny positive time offset avoids endpoint-roundoff at phi=pi.
        z, rho = plane(ref["qs"],ref["ts"]+np.log(ref["rs"]-1)+1.e-6)
        self.assertAlmostEqual(z,-ref["rs"],places=6)
        self.assertLess(rho,2.e-6)

    def test_traceless_positive_and_limits(self):
        o = Orbit(SAMPLE)
        x = np.array([[.5,.7,.1],[1.,0.,.8],[7.,1.,1.]])
        for c in (-.1,.1):
            m = Axial(o,c2=c)
            for t in (450., 895., 898., 910.):
                g = m.metric(t,x)
                g0 = Axial(o).metric(t,x)
                self.assertTrue(np.all(np.linalg.eigvalsh(g[:,1:,1:])>0))
                np.testing.assert_allclose(np.linalg.det(g),np.linalg.det(g0),rtol=2.e-12)
                np.testing.assert_array_equal(g[-1],g0[-1])
                if t in (450.,910.):
                    np.testing.assert_array_equal(g,g0)
                else:
                    self.assertGreater(np.max(abs(g-g0)),1.e-6)
