import unittest
import numpy as np

from engines.binary_black_hole.physics.orbit import EARLIEST
from experiments.binary_black_hole.round2_optics.run import Single, pixel_grid
from experiments.binary_black_hole.round4_optics.normalized import initial, null_data, trace, rhs
from experiments.binary_black_hole.round4_optics.controls import control
from experiments.binary_black_hole.causal.rays import Status


class Normalized(unittest.TestCase):
    def test_flat(self):
        d = trace(Single(None), 0., pixel_grid(3), position=(1., 0., 0.),
                  budget=6., step=.25, radius=3., azimuth=.3)
        np.testing.assert_array_equal(d["status"], 1)
        np.testing.assert_allclose(d["frequency"], 1.)
        self.assertAlmostEqual(d["elapsed"][1, 1], 4.)
        np.testing.assert_allclose(np.linalg.norm(d["state"][..., :3], axis=-1), 3.)

    def test_scale_invariance(self):
        m = Single(.6)
        y = initial(m, 0., [(0., .1)]*2)
        y[:, 6] = [-1200., 1200.]
        dy = rhs(m, 0., y, np.zeros(2, dtype=int))
        np.testing.assert_allclose(dy[0], dy[1])
        self.assertAlmostEqual(dy[0, 3:6] @ y[0, 3:6], 0.)
        g = m.metric(0., y[:, :3])
        k, _ = null_data(g, y[:, 3:6])
        np.testing.assert_allclose(np.einsum("ni,nij,nj->n", k, g, k), 0., atol=1.e-14)

    def test_radial_schwarzschild(self):
        # Outgoing dr/dt=(r-2)/(r+2); Killing energy -p_t is conserved.
        m = Single(0.)
        y = trace(m, 0., [0., 0.], position=(9., 0., 0.), budget=12., step=.125)
        self.assertEqual(y["status"], 0)
        self.assertTrue(np.isnan(y["frequency"]))
        r = y["state"][0]
        self.assertAlmostEqual(9-r+4*np.log(7/(r-2)), 12., places=6)
        self.assertAlmostEqual(np.exp(y["state"][6])*(r-2)/(r+2),
                               np.sqrt(11/9)*7/11, places=6)

    def test_critical_sides(self):
        for spin in (0., .6):
            d = control(spin, step=.25)
            self.assertEqual(d["status"], [0, 1, 0, 1])
            self.assertLess(np.max(np.abs(d["inner_radius_offset"])), 1.e-6)
            self.assertLess(np.max(np.abs(d["outer_impact_errors"])), 1.e-4)

    def test_time_boundary(self):
        d = trace(Single(None), EARLIEST, [0., 0.], budget=.25)
        self.assertEqual(d["status"], Status.TIME_DOMAIN_EXCEEDED)
        self.assertEqual(d["elapsed"], 0.)
        self.assertTrue(np.isnan(d["log_energy"]))
        with self.assertRaises(ValueError):
            trace(Single(None), 0., [0., 0.], budget=.1)
