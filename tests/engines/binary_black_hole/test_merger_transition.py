import unittest
from pathlib import Path

import numpy as np

from engines.binary_black_hole.merger.transition import (
    Transition, TransitionCandidate, Window, frozen_v1,
)
from engines.binary_black_hole.physics.orbit import Orbit


class TransitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.orbit = Orbit(Path("engines/binary_black_hole/examples/gw150914.npz"))
        cls.points = np.array([[0., 0., .5], [2., 0., .5], [4., 0., 1.]])
        cls.baseline = frozen_v1(cls.orbit)

    def test_weights_and_derivatives(self):
        for shape in ("quintic", "septic", "bump"):
            w = Window(-12, 2, shape)
            self.assertEqual(w.evaluate(-12), (0, 0, 0))
            self.assertEqual(w.evaluate(2), (1, 0, 0))
            self.assertEqual(w.evaluate(-5)[0], .5)
            eps = 1e-4
            for t in (-11., -9., -5., -2., 1.):
                val, d, dd = w.evaluate(t)
                wp, dp, _ = w.evaluate(t+eps)
                wm, dm, _ = w.evaluate(t-eps)
                self.assertTrue(0 <= val <= 1 and d >= 0)
                self.assertAlmostEqual(d, (wp-wm)/(2*eps), places=9)
                self.assertAlmostEqual(dd, (dp-dm)/(2*eps), places=9)

    def test_frozen_baseline_and_single_kerr(self):
        probe = TransitionCandidate(self.orbit, model="adm")
        for dt in (-40, -8, -5, 0, 2.99, 3, 10.):
            t = self.orbit.common+dt
            np.testing.assert_allclose(probe.metric(t, self.points),
                                       self.baseline.metric(t, self.points),
                                       rtol=1e-14, atol=1e-14)
        w = Window(-12, 2, "septic")
        kinetic = TransitionCandidate(self.orbit, model="adm",
                                      transition=Transition(w,w,w,w,"center_derivative"))
        for t in (self.orbit.common-12, self.orbit.common+5):
            np.testing.assert_array_equal(kinetic.metric(t, self.points),
                                          self.baseline.metric(t, self.points))

    def test_invalid_configs(self):
        for args in ((0., 0.), (-8., 4.), (float("nan"), 3.), (-8., 3., "other")):
            with self.assertRaises(ValueError):
                Window(*args)
        with self.assertRaises(ValueError):
            Transition(boost_rule="center_derivative")
