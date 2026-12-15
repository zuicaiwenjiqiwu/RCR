import unittest

import numpy as np

from engines.binary_black_hole.merger.transition import frozen_v1
from engines.binary_black_hole.physics.orbit import Orbit
from experiments.binary_black_hole.causal.limits import Static
from experiments.binary_black_hole.horizons.run import SAMPLE
from experiments.binary_black_hole.metric_corrections.model import CorrectedADM, Correction
from experiments.binary_black_hole.metric_corrections.run import HOLDOUT, TRAIN, validate
from experiments.binary_black_hole.residuals.diagnostics import diagnostics


class Single(Static):
    def bodies(self, t):
        return [(1., self.chi, np.zeros(3), np.zeros(3))]


class CorrectionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.orbit = Orbit(SAMPLE)
        cls.points = np.random.default_rng(31).normal(size=(3, 4, 3)).transpose(1, 0, 2)
        cls.v1 = frozen_v1(cls.orbit)

    def test_identity_and_support(self):
        none = CorrectedADM(self.orbit)
        v2 = CorrectedADM(self.orbit, correction=Correction(.2, -.2, .2))
        for t in (875., self.orbit.common-8, 895., 898., self.orbit.common+3, 910.):
            np.testing.assert_array_equal(none.metric(t, self.points), self.v1.metric(t, self.points))
            if t not in (895., 898.):
                np.testing.assert_array_equal(v2.metric(t, self.points), self.v1.metric(t, self.points))
        x = np.array([[6., 0., 0.], [8., 1., 1.], [1., 1., .5]])
        np.testing.assert_array_equal(v2.metric(895., x)[:2], self.v1.metric(895., x)[:2])
        self.assertGreater(np.max(abs(v2.metric(895., x)[2]-self.v1.metric(895., x)[2])), .01)
        for o in (Static(0., .69), Single(0., .69)):
            m = CorrectedADM(o, correction=Correction(.2, -.2, .2))
            np.testing.assert_array_equal(m.metric(98., self.points), frozen_v1(o).metric(98., self.points))

    def test_adm_identity_and_shift_convention(self):
        for c in (Correction(.2), Correction(.2, -.2), Correction(.2, 0., -.2)):
            m = CorrectedADM(self.orbit, correction=c)
            x = self.points
            w = m.envelope(895., x)
            self.assertTrue(np.all((0 < w) & (w <= 1)))
            a, b = self.v1.metric(895., x), m.metric(895., x)
            gamma = b[..., 1:, 1:]
            np.testing.assert_allclose(gamma, a[..., 1:, 1:]*np.exp(c.spatial*w)[..., None, None])
            alpha2 = -1./np.linalg.inv(a)[..., 0, 0]*np.exp(2*c.lapse*w)
            np.testing.assert_allclose(np.linalg.det(b), -alpha2*np.linalg.det(gamma), rtol=1e-12)
            self.assertTrue((np.linalg.eigvalsh(gamma) > 0).all())
            def beta(g):
                return np.linalg.solve(g[..., 1:, 1:], g[..., 1:, :1])[..., 0]
            np.testing.assert_allclose(beta(b), beta(a)*(1+c.shift*w[..., None]), atol=1e-14)
            np.testing.assert_allclose(b[0, 0], m.metric(895., x[0, 0]), atol=1e-14)

    def test_stencil_consistency(self):
        m = CorrectedADM(self.orbit, correction=Correction(.2, 0., -.2))
        d = diagnostics(m, 898., self.points.reshape(-1, 3), .005)
        self.assertTrue((d["flags"] == 0).all())
        np.testing.assert_allclose(d["H_adm"], d["H"], rtol=1e-11, atol=1e-11)
        self.assertLess(d["ortho_error"].max(), 1e-12)
        self.assertFalse(set(HOLDOUT) & set(TRAIN))
        row = validate({"adm-v1": self.v1, "candidate": m}, 895., 1.5, 4)
        self.assertEqual(row["common_count"], 64)
        self.assertEqual(row["models"]["adm-v1"]["paired_worse_count"], [0]*4)

    def test_reject_invalid(self):
        for bad in (np.inf, np.nan, -.51, .51):
            with self.assertRaises(ValueError):
                Correction(bad)
        for kw in (dict(start=-12.), dict(model="sks")):
            with self.assertRaises(ValueError):
                CorrectedADM(self.orbit, **kw)
        with self.assertRaises(ValueError):
            CorrectedADM(self.orbit, correction=Correction(.2)).metric(895., [np.nan]*3)
