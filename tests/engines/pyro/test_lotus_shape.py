"""Timing checks for the ordinary lotus preview."""
import unittest

import numpy as np

from experiments.pyro.fire_lotus import lotus_shape as shape
from experiments.pyro.fire_lotus import lotus_fire


class LotusTimingTests(unittest.TestCase):
    def test_fire_uses_approved_surface(self):
        for inner, count in [(False, 6), (True, 3)]:
            for t in (0., shape.INNER_START, 3.5, 6.):
                mesh = lotus_fire.layer(t, inner)
                self.assertEqual(len(mesh), count)
                for i, p in enumerate(mesh):
                    restored = (p - [.8, .8, .125]) * (1.308 / .644)
                    np.testing.assert_allclose(restored, shape.petal(t, inner, i), atol=1e-14)

    def test_fire_supply(self):
        np.testing.assert_allclose(lotus_fire.rates(0., .01), [.01, 0., 0.])
        np.testing.assert_allclose(lotus_fire.rates(6., .01), [.01, .081, .272])
        early = lotus_fire.rates(1., .01)
        self.assertEqual(early[1], 0.)
        self.assertGreater(early[2], 0.)
        self.assertGreater(lotus_fire.rates(shape.INNER_START, .01)[1], 0.)

    def test_release_by_tip_travel(self):
        for i in range(6):
            def radius(t):
                return np.linalg.norm(shape.petal(t, False, i, 1., 0.)[:2])

            travel = radius(shape.OUTER_END) - radius(0)
            moved = radius(shape.INNER_START) - radius(0)
            self.assertAlmostEqual(moved / travel, .70, places=12)

    def test_overlap_and_holds(self):
        self.assertLess(shape.OUTER_START, shape.INNER_START)
        self.assertLess(shape.INNER_START, shape.OUTER_END)
        self.assertLess(shape.OUTER_END, shape.INNER_END)
        for inner, start, end in [(False, shape.OUTER_START, shape.OUTER_END),
                                  (True, shape.INNER_START, shape.INNER_END)]:
            np.testing.assert_array_equal(shape.petal(0, inner, 0), shape.petal(start, inner, 0))
            np.testing.assert_array_equal(shape.petal(7, inner, 0), shape.petal(end, inner, 0))
            times = np.arange(shape.FRAMES) / shape.FPS
            radii = [np.linalg.norm(shape.petal(t, inner, 0, 1., 0.)[:2])
                     for t in times if start <= t <= end]
            self.assertTrue(np.all(np.diff(radii) > 0))
