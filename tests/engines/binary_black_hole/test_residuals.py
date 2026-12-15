import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from engines.binary_black_hole.physics.candidates import Candidate
from engines.binary_black_hole.physics.metric import FLAT
from engines.binary_black_hole.physics.orbit import Orbit
from experiments.binary_black_hole.causal.compare import SAMPLE
from experiments.binary_black_hole.residuals.diagnostics import diagnostics, decompose
from experiments.binary_black_hole.residuals.run import snapshot, exterior


class Expanding:
    def raw(self, t, p):
        # gamma_ij = exp(2tx) delta_ij at t=0 gives K=-3x and M_x=+2.
        g = np.broadcast_to(FLAT, (len(p), 4, 4)).copy()
        g[:, 1:, 1:] *= np.exp(2*t*p[:, 0, None, None])
        return g


class ResidualTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.orbit = Orbit(SAMPLE)
        cls.sks = Candidate(cls.orbit)
        cls.adm = Candidate(cls.orbit, "adm")

    def test_signed_constraints_and_sources(self):
        p = np.array([[.25, 0, 0], [-.5, .4, .1]])
        v = diagnostics(Expanding(), 0., p, .0005)
        np.testing.assert_allclose(v["K_trace"], -3*p[:, 0], rtol=1e-6)
        np.testing.assert_allclose(v["H"], 6*p[:, 0]**2, rtol=1e-6)
        np.testing.assert_allclose(v["momentum"], [[2, 0, 0]]*2, atol=1e-6)
        np.testing.assert_allclose(v["R4"], 12*p[:, 0]**2, rtol=1e-6)
        np.testing.assert_allclose(v["T_eff"][:, 0, 0], v["H_adm"]/(16*np.pi), atol=1e-9)
        np.testing.assert_allclose(v["Rkk_axes"], [[-4, 0, 0, 4, 0, 0]]*2, atol=2e-6)

    def test_single_kerr(self):
        err = []
        for h in (.04, .02, .01):
            v = diagnostics(self.adm, 910., [[2., 1., .5]], h)
            self.assertLess(v["ortho_error"][0], 1e-13)
            # A difference of second derivatives amplifies FP64 roundoff as h^-2.
            np.testing.assert_allclose(v["Ricci"], v["Ricci"].swapaxes(1, 2),
                                       atol=8*np.finfo(float).eps/h**2, rtol=0)
            err.append(v["epsilon_R"][0])
        self.assertTrue(all(3.9 < a/b < 4.1 for a, b in zip(err, err[1:])))

    def test_differential_relation(self):
        p = np.array([[2., .5, .5], [1., .5, .75]])
        s, a = [diagnostics(m, 875., p, .0025) for m in (self.sks, self.adm)]
        r = decompose(s, a)
        self.assertLess(r["K_defect"].max(), 1e-13)
        self.assertLess(abs(r["H_defect"]).max(), 1e-8)
        self.assertLess(r["momentum_defect"].max(), 1e-8)
        self.assertGreater(r["momentum_extra_norm"].min(), 1e-3)

        # Independent check using Q and D, differentiating the lapse ratio itself.
        def ratio(x):
            g = self.sks.raw(875., x)
            return np.sqrt((1-self.sks.q(875., x))*(2+g[:, 0, 0])/np.linalg.det(g[:, 1:, 1:]))
        np.testing.assert_allclose(r["f"], ratio(p), atol=1e-13)
        df = np.column_stack([(ratio(p+u)-ratio(p-u))/2e-5 for u in 1e-5*np.eye(3)])
        np.testing.assert_allclose(r["grad_f"], df, atol=2e-5)

    def test_disk_and_bad_stencil(self):
        p = [[0,0,0], [0,0,.01], [2,1,1]]
        r = diagnostics(self.adm, 910., p, .01)
        self.assertTrue(r["flags"][0] & 1)
        self.assertEqual(r["flags"][1], 4)
        self.assertEqual(r["flags"][2], 0)
        self.assertTrue(np.isnan(r["H"][:2]).all())
        self.assertTrue(np.isfinite(r["H"][2]))
        r = diagnostics(self.sks, 875., [[.189, -.006, 0]], .0025)
        self.assertTrue(r["flags"][0] & 2)
        with self.assertRaises(ValueError):
            diagnostics(self.adm, 910., p, 0.)

    def test_common_support_matches_old_profile(self):
        with tempfile.TemporaryDirectory() as tmp:
            axis = (np.arange(12)+.5)*.5-3
            r = snapshot(self.orbit, 875, axis, Path(tmp))
            ref = json.loads((Path(__file__).resolve().parents[3]/
                              "experiments/binary_black_hole/results/2026-12-15/"
                              "bbh-causal-profile/refinement.json").read_text())
            self.assertEqual(r["band_changes"]["count"], ref["count"])
            self.assertIsNone(r["adm"]["exterior"])
            self.assertEqual(r["adm"]["repaired_domain"]["count"], r["q_ge_1_count"])
            for m, key in (("sks", "SKS"), ("adm", "ADM-SKS")):
                np.testing.assert_allclose([r[m]["band"]["p95"][k] for k in ("H","momentum_norm","R4")],
                                           ref["p95"][key][-1][:3], atol=1e-7, rtol=0)
            with np.load(Path(tmp)/"fields_875.npz") as data:
                self.assertEqual(data["sks_Ricci"].shape, (12, 12, 12, 4, 4))
                self.assertTrue(np.all(data["adm_exterior"] == -1))
                self.assertTrue(np.all(np.isnan(data["f"][data["sks_flags"] != 0])))
        source, mask = exterior(self.orbit, 910, np.array([[1.,0.,0.], [2.,0.,0.]]), "adm")
        self.assertEqual(source, "exact_Kerr")
        self.assertEqual(mask.tolist(), [False, True])
