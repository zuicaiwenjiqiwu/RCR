import json
from pathlib import Path
import unittest

import numpy as np

from engines.binary_black_hole.physics.candidates import Candidate
from engines.binary_black_hole.physics.metric import _superposition
from engines.binary_black_hole.physics.orbit import Orbit
from experiments.binary_black_hole.causal.limits import MODELS, Static, run


class CandidateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.orbit = Orbit(Path(__file__).resolve().parents[3] /
                          "engines/binary_black_hole/examples/gw150914.npz")

    def test_limits(self):
        data = run()
        json.dumps(data, allow_nan=False)
        for row in data["E01"]:
            s = 4/row["d"]
            self.assertAlmostEqual(row["Q"], s*s)
            self.assertAlmostEqual(row["sks"]["det"], s*s-1)
            self.assertAlmostEqual(row["adm"]["det"], -1)
            self.assertAlmostEqual(row["adm"]["abs_dx_dt"], 1/(1+s))
            self.assertLess(row["hybrid"]["det"], 0)
        for key in ("E02", "E03"):
            for model in MODELS:
                self.assertLess(max(data[key][model].values()), 2e-14)
        for row in data["E04"]:
            s = 4/row["d"]
            self.assertAlmostEqual(row["adm_minus_sks_max_abs"], s*s/(1+s))
            self.assertEqual(row["hybrid_minus_sks_max_abs"], 0.)

    def test_domains(self):
        for kw in (dict(model="x"), dict(low=-.1), dict(high=1),
                   dict(start=2., end=2.), dict(end=4.), dict(low=.8)):
            with self.assertRaises(ValueError):
                Candidate(self.orbit, **kw)
        for model in MODELS:
            c = Candidate(self.orbit, model)
            for t, point in [(-1001., [1., 2., 3.]), (903., [0.]*3),
                             (903., [np.nan, 1., 2.]), (np.inf, [1.]*3)]:
                with self.assertRaises(ValueError):
                    c.metric(t, point)
        for d in (3., 4.):
            with self.assertRaises(ValueError):
                Candidate(Static(d)).metric(0., [0.]*3)

    def test_interpolation(self):
        # Q=.5625, midpoint of [.375,.75], so squared lapse is geometric mean.
        o = Static(16/3)
        c = Candidate(o, "hybrid", low=.375, high=.75)
        self.assertAlmostEqual(c.metric(0., [0.]*3)[0, 0], -np.sqrt(.25/1.75))
        point = [2., -3., 4.]
        c = Candidate(self.orbit, "adm", end=1.)
        np.testing.assert_array_equal(c.metric(self.orbit.common+1, point),
                                      c.metric(903., point))

    def test_moving_batch(self):
        p = np.random.default_rng(4).normal(size=(5, 10, 4, 3)).transpose(2, 0, 1, 3)
        sks, adm, hybrid = [Candidate(self.orbit, m) for m in MODELS]
        for t in (450., 890., 895., 903.):
            g = sks.raw(t, p)
            np.testing.assert_array_equal(g, _superposition(self.orbit, t, p))
            q = sks.q(t, p)
            np.testing.assert_allclose(np.linalg.det(g), q-1, atol=2e-12, rtol=1e-12)
            a, h = adm.metric(t, p), hybrid.metric(t, p)
            for candidate in (a, h):
                np.testing.assert_array_equal(g[..., 1:, :], candidate[..., 1:, :])
                self.assertTrue(((np.linalg.eigvalsh(candidate) < 0).sum(axis=-1) == 1).all())
            np.testing.assert_array_equal(h[q <= .3], g[q <= .3])
            np.testing.assert_array_equal(h[q >= .8], a[q >= .8])
            if t == 890.:
                self.assertTrue((q > 1).any())
                self.assertTrue(((q > .3) & (q < .8)).any())
