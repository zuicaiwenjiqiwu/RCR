import os
import unittest
import numpy as np


@unittest.skipUnless(os.getenv("RCR_TEST_OPENCL") == "1", "set RCR_TEST_OPENCL=1 on an OpenCL executor")
class Parity(unittest.TestCase):
    def test_reference_parity(self):
        from engines.kerr_infall.backends.parity import compare
        report = compare()
        self.assertTrue(report["passed_by_precision"]["fp64"], report)
        self.assertTrue(all(report["coverage"][i] > 0 for i in [0,2,3,4]))

    def test_tile_edges_and_input(self):
        from engines.kerr_infall.physics import solve_worldline
        from engines.kerr_infall.backends import trace_rays, equirectangular
        w = solve_worldline()
        s = w.sample(w.tau_horizon)
        d = equirectangular(32,16)
        single = trace_rays(s, d, backend="opencl", tile_rays=1024)
        tiled = trace_rays(s, d, backend="opencl", tile_rays=37)
        for key in ["direction","status","shift","rgb","steps"]:
            np.testing.assert_allclose(single[key], tiled[key], atol=1e-9)
        with self.assertRaises(ValueError):
            trace_rays(s, d*2, backend="opencl")
