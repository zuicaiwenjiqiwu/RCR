"""CPU geometry packing checks + opt-in actual OpenCL comparison (no fallback)."""
import os
import unittest
from dataclasses import replace

import numpy as np

from engines.binary_black_hole.backends.opencl.normalized import orbit_table, trace as trace_cl
from engines.binary_black_hole.physics.candidates import Candidate
from engines.binary_black_hole.physics.metric import FLAT, kerr_term
from engines.binary_black_hole.physics.orbit import Orbit
from experiments.binary_black_hole.round2_optics.run import SAMPLE, pixel_grid
from experiments.binary_black_hole.round4_optics.normalized import initial, trace


class OpenCLNormalized(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metric=Candidate(Orbit(SAMPLE),"adm")

    def test_packing_same_metric_regular_transition_remnant(self):
        x=np.array([2.,.45,.5])
        for model in (self.metric,replace(self.metric,start=-12.)):
            for time in (890.,898.,902.,905.):
                for j,row in enumerate(orbit_table(model,time,.25,2)):
                    parts=[kerr_term(x,m,a,c,v) for m,a,*cv in row if m>0
                           for c,v in [(np.asarray(cv[:3]),np.asarray(cv[3:]))]]
                    g=sum(parts,FLAT.copy())
                    if len(parts)==2:
                        b=g[0,1:]
                        g[0,0]=b@np.linalg.solve(g[1:,1:],b)-1/(2+g[0,0])
                    np.testing.assert_allclose(g,model.raw(time-j*.125,x),atol=2e-14,rtol=2e-14)

    def test_unsupported_candidate_is_rejected(self):
        with self.assertRaises(ValueError):
            orbit_table(replace(self.metric,model="hybrid"),898.,.25,2)

    @unittest.skipUnless(os.getenv("RCR_BBH_OPENCL_TEST"),"explicit OpenCL device required")
    def test_small_keyframe_against_fp64(self):
        uv=pixel_grid(6)
        cpu=trace(self.metric,898.,uv,budget=52.)
        gpu=trace_cl(self.metric,898.,initial(self.metric,898.,uv).reshape(6,6,7),budget=52.,
                     device_type=os.environ["RCR_BBH_OPENCL_TEST"],match=os.getenv("RCR_CL_MATCH",""),
                     tile_rays=13)
        np.testing.assert_array_equal(cpu["status"],gpu["status"])
        hit=cpu["status"]==1
        self.assertGreater(hit.sum(),0)
        np.testing.assert_allclose(cpu["state"][hit,:3],gpu["state"][hit,:3],atol=1e-5,rtol=0)
        np.testing.assert_allclose(cpu["log_energy"][hit],gpu["log_energy"][hit],atol=1e-5,rtol=0)
