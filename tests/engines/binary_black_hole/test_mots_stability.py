import unittest
from unittest.mock import patch
import numpy as np
from experiments.binary_black_hole.horizons.stability import principal, null_energy
from experiments.binary_black_hole.horizons.mots_tube import local_tube
from experiments.binary_black_hole.horizons.mots_branches import models, roots
from experiments.binary_black_hole.horizons.run import SAMPLE
from engines.binary_black_hole.physics.orbit import Orbit
from experiments.binary_black_hole.round2_optics.run import Single


class MotsStabilityTest(unittest.TestCase):
    def test_schwarzschild_proper_normal(self):
        obj = Single(0.)
        c = np.array([2*np.sqrt(4*np.pi)])
        p = principal(obj.metric, 0., np.zeros(3), c, 3, 8)
        self.assertTrue(p["one_signed"])
        self.assertAlmostEqual(p["eigenvalue"], .25, places=6)
        self.assertGreater(p["gap"], 0)

    def test_kerr_null_stress_is_truncation(self):
        obj = Single(0.)
        c = np.array([2*np.sqrt(4*np.pi)])
        a,b = [null_energy(obj, 0., np.zeros(3), c, 0, 6, h) for h in (.02,.01)]
        self.assertTrue(a["valid"].all() and b["valid"].all())
        self.assertLess(a["max_null_defect"], 1e-14)
        self.assertLess(abs(b["value"]).max(), abs(a["value"]).max()*.27)

    def test_stationary_tube(self):
        row = local_tube(Single(0.), 0., .1, seed=2., L=5, n=9)
        self.assertTrue(row["root_screen"])
        self.assertAlmostEqual(row["area"], 16*np.pi, places=6)
        self.assertAlmostEqual(row["darea_dt"], 0., places=10)
        self.assertLess(abs(row["normal_sq_max"]), 1.e-7)
        self.assertLess(row["theta_in_max"], 0.)

    def test_seed_evidence_and_transition_contract(self):
        trials, fits = roots(Single(0.).metric, 0., seeds=(1.6, 2.3, 2.9))
        self.assertEqual(len(fits), 1)
        self.assertEqual(len(trials), 3)
        self.assertTrue(all(x["status"] in ("root", "coarse_repeat") for x in trials))
        tr, _ = models(Orbit(SAMPLE))["staggered-kinematic"]
        self.assertEqual(tr["boost_rule"], "center_derivative")
        self.assertEqual(tr["center"], dict(start=-12., end=3., shape="septic"))

    def test_small_expansion_at_infinity_is_not_a_root(self):
        fake = dict(validation={"peak": 1.e-9, "min_radius": 1e9, "max_radius": 1e9},
                    status="step_tolerance")
        with patch("experiments.binary_black_hole.horizons.mots_branches.solve",return_value=fake):
            trials, found = roots(Single(0.).metric, 0., seeds=(1.7,))
        self.assertFalse(found)
        self.assertEqual(trials[0]["status"], "escaped_radius_domain")
