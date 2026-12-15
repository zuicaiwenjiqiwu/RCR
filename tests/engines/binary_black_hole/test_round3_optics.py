import unittest

import numpy as np

from experiments.binary_black_hole.round2_optics.run import Single,pixel_grid
from experiments.binary_black_hole.round3_optics.long_trace import trace_budget,Reason
from experiments.binary_black_hole.round3_optics.beam_integrals import beam_integrals,batched_geometry
from engines.binary_black_hole.optics.jacobi import geometry


class BudgetTest(unittest.TestCase):
    def test_continuation_and_guard(self):
        kw=dict(position=(1.,0.,0.),radius=2.,field=.65,step=.25,caps=(.5,10.),budgets=(1.,3.,5.))
        m=Single(None); uv=pixel_grid(5)
        a=trace_budget(m,0.,uv,**kw)
        self.assertTrue(np.all(a["reason"][0,0]==Reason.MOMENTUM_GUARD))
        self.assertTrue(np.all(a["reason"][0,1]==Reason.BUDGET))
        self.assertTrue(np.all(a["reason"][-1,1]==Reason.SPHERE))
        self.assertAlmostEqual(a["elapsed"][-1,1,2,2],3.)
        self.assertLess(np.max(a["residual"]),2e-15)
        kw["budgets"]=(3.,)
        b=trace_budget(m,0.,uv,**kw)
        np.testing.assert_array_equal(a["reason"][1],b["reason"][0])
        np.testing.assert_allclose(a["elapsed"][1],b["elapsed"][0],atol=0,rtol=0)

    def test_beam_flat_floor(self):
        result=beam_integrals(Single(None),0.,[0.,0.],4.,position=(1.,0.,0.),radius=2.)
        self.assertEqual(result["status"],"finite_sphere")
        self.assertAlmostEqual(result["travel"],3.)
        self.assertAlmostEqual(result["affine"],3.)
        self.assertAlmostEqual(result["jacobi_det"],9.)
        self.assertIsNone(result["eta_optical"])
        self.assertIsNone(result["squared_integral_ratio"])
        self.assertEqual(result["eta_denominator_flag"],"below_floor")
        self.assertEqual(result["squared_denominator_flag"],"below_floor")

    def test_batch_curvature(self):
        q=np.array([898.,8.,.2,.4])
        for a,b in zip(geometry(Single(.6),q,.006),batched_geometry(Single(.6),q,.006)):
            np.testing.assert_allclose(a,b,atol=1e-10,rtol=0)

    def test_unreached_is_not_zero(self):
        result=beam_integrals(Single(None),0.,[0.,0.],1.,position=(9.,0.,.35),radius=13.)
        self.assertEqual(result["status"],"beam_failure")
        self.assertNotIn("j_ricci",result)
