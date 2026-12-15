"""End-to-end independent checks of the phase-02 spacetime implementation.

The separated Carter radial potential uses a different formulation than the
Cartesian Christoffel integrator. The curvature oracle is the equatorial
Kerr Kretschmann invariant, 48/r^6 in geometric units.
"""

import math
import unittest
import numpy as np

from engines.kerr_infall.physics.geometry import geometry, horizons, riemann
from engines.kerr_infall.physics.observer import solve_worldline


class IndependentPhysics(unittest.TestCase):
    def test_carter_radial_quadrature_across_horizon(self):
        x, weight = np.polynomial.legendre.leggauss(64)
        for a, lz, r0, r_end in ((0., 0., 8., .8), (.7, .5, 8., .8),
                                 (.7, 1.25, 12., .8)):
            w = solve_worldline(spin=a, lz=lz, energy=1., r0=r0, r_end=r_end)
            for radius, actual in ((horizons(a)[0], w.tau_horizon),
                                   (r_end, w.tau_end)):
                dr = (r0 - radius) / 2
                r = radius + dr * (x + 1)
                delta = r*r - 2*r + a*a
                potential = (r*r + a*a - a*lz)**2 - delta*(r*r + (lz-a)**2)
                expected = dr * (weight @ (r*r/np.sqrt(potential)))
                self.assertAlmostEqual(actual, expected, delta=2e-8)
            frame = w.sample(w.tau_horizon)
            self.assertLess(frame["orthonormality_error"], 5e-8)
            self.assertAlmostEqual(frame["radius"], horizons(a)[0], delta=1e-8)

    def test_vacuum_and_curvature_on_both_sides(self):
        a = .7
        outer, _ = horizons(a)
        for r in (6., outer + 1e-5, outer, outer - 1e-5, .8):
            X = np.array([0., math.hypot(r,a), 0., 0.])
            g, inverse, _ = geometry(X, a)
            R = riemann(X, a)
            ricci = np.einsum("ijil->jl", R)
            lower = np.einsum("ai,ijkl->ajkl", g, R)
            kretschmann = np.einsum("abcd,ae,bf,cg,dh,efgh", lower,
                                    inverse, inverse, inverse, inverse, lower,
                                    optimize=True)
            self.assertLess(np.max(np.abs(ricci)), 1e-10)
            self.assertAlmostEqual(kretschmann/(48/r**6), 1., delta=1e-10)


if __name__ == "__main__":
    unittest.main()
