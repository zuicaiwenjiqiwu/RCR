from pathlib import Path
import unittest

import numpy as np

from engines.binary_black_hole.physics.metric import FLAT, kerr_term, metric, signature_scan
from engines.binary_black_hole.physics.orbit import Orbit, MATCH, START, END
from engines.binary_black_hole.physics.ray import trace, tetrad

SAMPLE = Path(__file__).resolve().parents[3]/"engines/binary_black_hole/examples/gw150914.npz"


class HybridTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.o = Orbit(SAMPLE)

    def test_data(self):
        self.assertAlmostEqual(self.o.common, 898.711912089024)
        self.assertAlmostEqual(self.o.mf, .952704327906237)
        self.assertAlmostEqual(self.o.chi, .687639510853875)
        self.assertEqual(self.o.psi4.shape, (3088, 3))
        with np.load(SAMPLE) as data:
            area, spin, mass = data["horizon"][-1, 1:]
            irr2 = area/(16*np.pi)
            self.assertAlmostEqual(mass**2, irr2+spin**2/(4*irr2), places=11)

    def test_matching(self):
        np.testing.assert_allclose(self.o.pn_polar(MATCH), self.o.nr(MATCH), atol=1e-12)
        for t in (0., START, MATCH, 500., END, 890.):
            # The second difference divided by h scales as h times acceleration.
            # Resolve the larger plunge acceleration with a shorter interval.
            h = .00001 if t > END else .0001
            f = self.o.relative
            self.assertLess(np.linalg.norm(f(t+h)+f(t-h)-2*f(t))/h, 2e-6)
            np.testing.assert_allclose(self.o.relative_state(t)[1],
                                       (f(t+h)-f(t-h))/(2*h), atol=1e-9)
        with self.assertRaises(ValueError):
            self.o.relative(-1100)

    def test_schwarzschild_and_boost(self):
        z = np.zeros(3)
        p = np.array([4., 0., 0.])
        l = np.array([1., 1., 0., 0.])
        np.testing.assert_allclose(kerr_term(p, 1., 0., z, z), .5*np.outer(l, l))
        v = np.array([.3, -.1, 0.])
        g = FLAT + kerr_term(p, .5, -.2, z, v)
        self.assertAlmostEqual(np.linalg.det(g), -1., places=13)

    def test_single_kerr_limit(self):
        p = np.array([3., -2., 1.])
        t = self.o.common+3
        g = metric(self.o, t, p)
        np.testing.assert_allclose(metric(self.o, t-1e-4, p), g, atol=1e-11, rtol=0.)
        self.assertAlmostEqual(np.linalg.det(g), -1., places=13)
        self.assertLess(abs(trace(self.o, 950., 4., 16)[0][-1, 4] -
                            trace(self.o, 950., 4., 16)[0][0, 4]), 1e-12)

    def test_signature(self):
        grid = signature_scan(self.o)["snapshots"]
        self.assertGreater(sum(grid[3]["invalid_per_plane"]), 0)
        self.assertEqual(sum(grid[-1]["invalid_per_plane"]), 0)
        with self.assertRaises(ValueError):
            metric(self.o, 903., np.zeros(3))
        g = metric(self.o, 875., [6., 0., 1.])
        e = tetrad(g)
        np.testing.assert_allclose(e @ g @ e.T, FLAT, atol=1e-13)

    def test_dynamic_ray(self):
        rays = [trace(self.o, 903., 16., n)[0] for n in (32, 64, 128)]
        err = [r[:, -1].max() for r in rays]
        self.assertTrue(err[0] > err[1] > err[2])
        self.assertLess(err[2], 1e-7)
        self.assertGreater(abs(rays[-1][-1, 4]-rays[-1][0, 4]), .01)
        self.assertTrue(np.all(np.diff(rays[-1][:, 0]) < 0))
        self.assertLess(np.linalg.norm(rays[2][-1, 1:4]-rays[1][-1, 1:4]),
                        np.linalg.norm(rays[1][-1, 1:4]-rays[0][-1, 1:4]))
