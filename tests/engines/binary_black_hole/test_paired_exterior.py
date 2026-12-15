import unittest

import numpy as np

from experiments.binary_black_hole.integration.exterior import paired_summaries, validate_alignment


class ExteriorPairTests(unittest.TestCase):
    def test_candidate_intersection_and_stencil(self):
        surfaces = [
            {"status": "low_residual_candidate", "center": [0, 0, 0], "L": 0,
             "coefficients": [r*np.sqrt(4*np.pi)]} for r in (1., 1.4)]
        points = np.array([[1.1, 0, 0], [0, 2., 0], [1.42, 0, 0], [0, -3., 0]])
        flags = np.zeros((2, 2, 4), dtype=int)
        flags[1, 0, 1] = 4  # Invalid coarse stencil, although outside both.
        arr = np.broadcast_to(np.arange(1., 5.)[None, None, :, None], (2, 2, 4, 4)).copy()
        arr[1, :, 3] *= 0.5
        r = paired_summaries(points, flags, arr, surfaces, .05)
        self.assertEqual(r["all_common"]["count"], 3)
        e = r["outside_both_candidates"]
        self.assertEqual(e["count"], 1)
        self.assertEqual(e["frozen"]["peak"], [4.]*4)
        self.assertEqual(e["wide"]["peak"], [2.]*4)

    def test_nonmatching_metadata_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "same sample"):
            validate_alignment({"sample_sha256": "a"}, {"sample_sha256": "b"})
