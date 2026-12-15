import unittest

import numpy as np

from engines.binary_black_hole.physics.orbit import Orbit
from experiments.binary_black_hole.merger.protocol import DEFAULT_SAMPLE
from experiments.binary_black_hole.merger.residual_scan import compare, configurations, event_times, grid


class MergerResidualScanTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.orbit = Orbit(DEFAULT_SAMPLE)
        cls.configs = list(configurations(cls.orbit))

    def test_grid_centers_and_breakpoints(self):
        points = grid(1.5, 4)
        self.assertEqual(points.shape, (64, 3))
        self.assertEqual(np.unique(points[:, 2]).tolist(), [-1.125, -.375, .375, 1.125])
        t = event_times(self.orbit, self.configs)
        for offset in (-16., -12., -8., -4., 0., 1., 3.):
            self.assertIn(self.orbit.common+offset, t)
        for time in (875., 895., 898., 900., 910.):
            self.assertIn(time, t)

    def test_same_kerr_remnant(self):
        points = grid(3., 4)
        report, raw = compare(910., points, self.configs)
        self.assertEqual(report["common_count"], len(points))
        self.assertTrue(raw["common"].all())
        for values in raw["values"]:
            np.testing.assert_equal(values, raw["values"][0])
        self.assertTrue(all(1.9 < row["step_p95_order"] < 2.1
                            for row in report["models"].values()))

    def test_invalid_rows_and_domain_support(self):
        points = np.array([[.189, -.006, 0.], [2., .5, .5]])
        report, raw = compare(875., points, self.configs)
        self.assertEqual(report["common_count"], 1)
        self.assertFalse(raw["common"][0])
        self.assertTrue(np.isnan(raw["values"][0, :, 0]).all())
        self.assertEqual(report["models"]["sks"]["native"]["count"], 1)
        self.assertEqual(report["models"]["adm-v1"]["native"]["count"], 2)
        self.assertEqual(report["models"]["adm-v1"]["pair_vs_v1"]["count"], 2)
