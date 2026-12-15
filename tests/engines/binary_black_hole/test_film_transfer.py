"""Transfer controls must not alter a ray's causal classification or trajectory."""
import os
import unittest

import numpy as np

from experiments.binary_black_hole.disk_transfer import run as disk
from experiments.binary_black_hole.film_scene import camera


class TestFilmTransfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = disk.Candidate(disk.Orbit(disk.SAMPLE), "adm", start=-12.)

    def test_checkpoint_bounds(self):
        v = np.zeros((1, 18))
        s = np.zeros(1)
        v[0, 16] = .1
        report = disk.audit(v, s, 320., split_M=240.)
        self.assertAlmostEqual(report["max_sampled_bound"], disk.tail_bound(.1, 80.))
        for split in [0., 1.1, 80., 120.]:
            with self.assertRaises(ValueError):
                disk.render(self.model, 898., camera(self.model, 898., 16),
                            80., .125, "cpu", "", "analytic", split_M=split)

    @unittest.skipUnless(os.getenv("RCR_BBH_OPENCL_TEST"), "explicit OpenCL device required")
    def test_controls_and_suffix(self):
        state = camera(self.model, 898., 32)
        def sample(q, budget=48., split=32.):
            return disk.render(self.model, 898., state, budget, .125,
                               os.environ["RCR_BBH_OPENCL_TEST"], os.getenv("RCR_CL_MATCH", ""),
                               "analytic", quality=q, split_M=split)[:2]
        v, s = sample("film")
        self.assertTrue(np.isin(s, [0, 1]).all())
        report = disk.audit(v, s, 48., split_M=32.)
        self.assertGreater(report["checked_suffixes"], 0)
        self.assertIsNone(report["infinite_tail_bound"])
        active = np.isfinite(v[..., 11])
        prev, ps = sample("film", 32., 16.)
        np.testing.assert_array_equal(active, ps == 0)
        np.testing.assert_allclose(v[..., 9], v[..., 0]-prev[..., 0], atol=1.e-12)
        for q in ("film_midpoint", "film_smooth", "film_unshifted", "film_dense"):
            z, tag = sample(q)
            np.testing.assert_array_equal(tag, s)
            np.testing.assert_allclose(z[..., 13:16], v[..., 13:16], rtol=0., atol=1.e-10)
            self.assertGreater(abs(z[..., 0]-v[..., 0]).max(), 1.e-9)
