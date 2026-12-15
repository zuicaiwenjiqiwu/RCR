import unittest

import numpy as np

from experiments.binary_black_hole.round2_optics.run import Single
from engines.binary_black_hole.optics.jacobi import camera_basis, geometry, screen_tidal, trace_beam
from experiments.binary_black_hole.round2_optics.diagnostic_map import pixel_grid, ray_grid, magnification, Status


class OpticsTest(unittest.TestCase):
    def test_flat_jacobi(self):
        z=trace_beam(Single(None),0.,(8.,0.,0.),(-1.,.3,-.1),1.)
        np.testing.assert_allclose(z["jacobi"],z["affine"][:,None,None]*np.eye(2),atol=1e-14)
        self.assertLess(np.max(abs(z["defects"])),1e-14)

    def test_schwarzschild_tidal(self):
        q=np.array([0.,8.,0.,0.])
        g,_,r,ric=geometry(Single(0.),q,.003)
        k,e=camera_basis(g,(-1.,.8,0.))
        angular_momentum=q[1]*(g@k)[2]
        observable=screen_tidal(r,ric,k,e)[0]
        exact=3.*angular_momentum**2/q[1]**5
        np.testing.assert_allclose(np.linalg.eigvalsh(observable),[-exact,exact],rtol=4e-6)
        self.assertLess(np.max(abs(ric)),2e-8)

    def test_finite_background(self):
        z=ray_grid(Single(None),0.,pixel_grid(7),radius=2.,position=(1.,0.,0.),duration=4.,
                   max_step=.25,field=.6)
        np.testing.assert_allclose(np.linalg.norm(z["xyz"],axis=-1),2.,atol=1e-14)
        self.assertTrue(np.all(z["status"]==Status.ESCAPED))
        np.testing.assert_allclose(z["observer_over_emitter_frequency"],1.,atol=1e-14)
        self.assertLess(np.max(z["peak_null_error"]),1e-14)
        self.assertAlmostEqual(z["travel_time"][3,3],3.)
        mu=magnification(z,2.,.6)
        self.assertTrue(np.all(np.isnan(mu[[0,-1]])))
        self.assertTrue(np.all(mu[1:-1,1:-1]>0))
        short=ray_grid(Single(None),0.,pixel_grid(3),radius=2.,position=(1.,0.,0.),duration=.5,
                       max_step=.25,field=.6)
        self.assertTrue(np.all(short["status"]==Status.CAUSAL_BOUNDARY_UNCERTAIN))
        self.assertTrue(np.all(np.isnan(short["observer_over_emitter_frequency"])))
