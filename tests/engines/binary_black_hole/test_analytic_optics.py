"""E36 controls: full gradients, boosted one-body, no invalid metric fallback."""
from dataclasses import replace
import os
import unittest

import numpy as np

from engines.binary_black_hole.backends.opencl import normalized
from engines.binary_black_hole.physics.analytic import metric_gradient, term_with_gradient
from engines.binary_black_hole.physics.candidates import Candidate
from engines.binary_black_hole.physics.metric import kerr_term
from engines.binary_black_hole.physics.orbit import Orbit
from experiments.binary_black_hole.analytic_optics.run import derivative_sweep, gate
from experiments.binary_black_hole.round2_optics.run import SAMPLE, pixel_grid
from experiments.binary_black_hole.round4_optics import normalized as reference


class AnalyticOptics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=Candidate(Orbit(SAMPLE),"adm")

    def test_all_times_and_windows(self):
        sweep=derivative_sweep(self.model.orbit)
        self.assertTrue(sweep["gate_passed"])
        self.assertEqual(len(sweep["rows"]),12)
        for row in sweep["rows"]:
            self.assertLess(row["errors"][1]["max"],.02*row["errors"][0]["max"])

    def test_boost_derivative(self):
        point=np.array([1.3,-.7,2.])
        args=(.91,.58,np.array([.2,.4,-.1]),np.array([.29,.3,-.12]))
        value,grad=term_with_gradient(point,*args)
        np.testing.assert_allclose(value,kerr_term(point,*args),rtol=1e-13,atol=1e-14)
        h=2.e-5
        dx=np.eye(3)*h
        fd=(kerr_term(point+dx,*args)-kerr_term(point-dx,*args))/(2*h)
        np.testing.assert_allclose(grad,fd,rtol=2.e-8,atol=2.e-10)

    def test_no_invalid_fallback(self):
        with self.assertRaises(ValueError):
            term_with_gradient(np.zeros(3),1.,.6,np.zeros(3),np.zeros(3))
        with self.assertRaises(ValueError):
            metric_gradient(replace(self.model,model="sks"),898.,np.ones(3))
        with self.assertRaises(ValueError):
            normalized.trace(self.model,898.,np.zeros((1,7)),derivative="unknown")

    def test_no_false_gate_on_classification_agreement(self):
        row=dict(status_differences=0,common_sphere=1,finite_frequency_common=1,
                 endpoint_max_M=.01,log_frequency_max_abs=1.e-5,bad_status=0,all_finite=True)
        self.assertFalse(gate(row))
        self.assertTrue(gate(dict(row,endpoint_max_M=1.e-7)))
        self.assertFalse(gate(dict(row,endpoint_max_M=1.e-7,all_finite=False)))

    @unittest.skipUnless(os.getenv("RCR_BBH_OPENCL_TEST"),"explicit OpenCL device required")
    def test_analytic_and_mixed_output(self):
        uv=pixel_grid(6)
        y=reference.initial(self.model,898.,uv).reshape(6,6,7)
        cpu=reference.trace(self.model,898.,uv,budget=52.)
        for precision in ("fp64","mixed"):
            d=normalized.trace(self.model,898.,y,budget=52.,device_type=os.environ["RCR_BBH_OPENCL_TEST"],
                               match=os.getenv("RCR_CL_MATCH",""),precision=precision,
                               derivative="analytic",tile_rays=13)
            np.testing.assert_array_equal(cpu["status"],d["status"])
            np.testing.assert_allclose(cpu["state"],d["state"],rtol=0,atol=1.e-4)
            np.testing.assert_allclose(cpu["log_energy"],d["log_energy"],rtol=0,atol=1.e-4)
            self.assertEqual(d["opencl"]["output_bytes"],36*10*(8 if precision=="fp64" else 4))
