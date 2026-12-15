import unittest

from experiments.binary_black_hole.round3_integration.kinematics import DEFAULT_SAMPLE, run


class MergerKinematics(unittest.TestCase):
    def test_frozen_and_optional_rules(self):
        rows = run(DEFAULT_SAMPLE, points=64)["records"]
        self.assertTrue(all(x["sampled_all_boosts_subluminal"] for x in rows.values()))
        self.assertGreater(rows["adm-v1"]["sampled_max_boost_minus_center_derivative_c"], .05)
        self.assertEqual(rows["staggered-kinematic"]["sampled_max_boost_minus_center_derivative_c"],0.)
        self.assertLess(rows["staggered-kinematic"]["center_derivative_fd_max_vector_error"],1e-7)
