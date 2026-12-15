import unittest
from types import SimpleNamespace

import numpy as np

from engines.binary_black_hole.physics.candidates import Candidate
from experiments.binary_black_hole.horizons.spectral import (
    frame, geometry, grid, harmonics, solve)
from experiments.binary_black_hole.horizons.stationary import benchmark


class HorizonTests(unittest.TestCase):
    def test_real_modes_and_cartesian_hessian(self):
        z, phi, w = grid(10)
        basis = frame(z, phi)
        jets = harmonics(6, z, phi)
        np.testing.assert_allclose((jets[0].T*w)@jets[0], np.eye(49), atol=1e-13)
        coeff = np.random.default_rng(42).normal(0., .01, 49)
        coeff[0] = np.sqrt(4*np.pi)*2.
        x, normal, hessian = geometry(np.zeros(3), basis, jets@coeff)

        def level(points):
            r = np.linalg.norm(points, axis=1)
            p = np.arctan2(points[:, 1], points[:, 0])
            return r-harmonics(6, points[:, 2]/r, p)[0]@coeff

        d = np.array([.5, -.8, .3])
        step = .0001
        fp, fm = level(x+step*d), level(x-step*d)
        np.testing.assert_allclose((fp-fm)/(2*step), normal@d, atol=1e-8)
        np.testing.assert_allclose((fp+fm-2*level(x))/step**2, d@hessian@d, atol=1e-6)

    def test_schwarzschild(self):
        metric = Candidate(SimpleNamespace(mf=1., chi=0., common=0.), "adm").metric
        fit = solve(metric, 10., np.zeros(3), 1.9, 2)
        check = fit["validation"]
        self.assertLess(check["peak"], 1e-8)
        self.assertAlmostEqual(check["Mirr"], 1., places=7)
        for key in ("length_xy", "length_xz"):
            self.assertAlmostEqual(check[key], 4*np.pi, places=6)
        with self.assertRaises(ValueError):
            solve(metric, 10., np.zeros(3), -1., 2)

    def test_kerr_order_and_warm_start(self):
        metric = Candidate(SimpleNamespace(mf=1., chi=.7, common=0.), "adm").metric
        fit = solve(metric, 10., np.zeros(3), 1.8, 4)
        high = solve(metric, 11., np.zeros(3), fit["coefficients"], 8)
        self.assertLess(high["validation"]["peak"], .01*fit["validation"]["peak"])
        self.assertAlmostEqual(high["validation"]["length_xy"], 4*np.pi, places=5)

    def test_generators(self):
        for chi in (0., .7):
            result = benchmark(1., chi, n=3, duration=5.)
            self.assertLess(result["exact_xyz_peak_over_mass"], 1e-6)
            self.assertLess(max(result["final_contraction_ratios"]), .4)
