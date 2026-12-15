import unittest
from types import SimpleNamespace

import numpy as np

from engines.binary_black_hole.physics.candidates import Candidate
from experiments.binary_black_hole.horizons.levelset import compare
from experiments.binary_black_hole.horizons.topology import seed_mesh
from experiments.binary_black_hole.round4_horizon import pinch
from experiments.binary_black_hole.round4_horizon.solver import (
    coefficients, diagnostics, evolve, redistance, rhs, slopes,
)


class HighOrderHorizonTest(unittest.TestCase):
    def test_flat_null_plane_and_shift_sign(self):
        xyz = np.indices((12, 13, 14), dtype=float)
        f = 3*xyz[0]-4*xyz[1]+2
        g = np.broadcast_to(np.diag([-1., 1., 1., 1.]), f.shape+(4, 4)).copy()
        g[..., 0, 1] = g[..., 1, 0] = .3
        g[..., 0, 0] += .3**2
        np.testing.assert_allclose(rhs(f, 1., coefficients(g)), 5-.3*3, atol=1e-12)

    def test_spatial_order(self):
        errors = []
        for n in (24, 48, 96):
            x = np.linspace(0., 2*np.pi, n, endpoint=False)
            f = np.sin(x)[:, None, None]
            pair = slopes(f, x[1], 0)
            errors.append(max(abs(d[:, 0, 0]-np.cos(x))[3:-3].max() for d in pair))
        self.assertLess(errors[-1], errors[-2]/20)
        self.assertLess(errors[-2], errors[0]/20)

    def test_redistance_locks_cut_edges(self):
        f = np.linalg.norm(np.indices((12,)*3)-5.5, axis=0)-3.
        a = redistance(f*2, 1.)
        self.assertGreater(float(abs(a-2*f).max()), .1)
        np.testing.assert_array_equal(f < 0, a < 0)
        for axis in range(3):
            b, c = (np.moveaxis(v, axis, 0) for v in (f, a))
            cut = b[1:]*b[:-1] <= 0
            for side in (slice(1, None), slice(None, -1)):
                np.testing.assert_array_equal(2*b[side][cut], c[side][cut])

    def test_connectivity_is_not_a_proof(self):
        f = np.ones((5,)*3)
        f[1, 1, 1] = f[2, 2, 2] = -1.
        row = diagnostics(f)
        self.assertEqual(row['interior_sizes'], [1, 1])
        self.assertEqual(row['components26'], 1)
        f[0, 0, 0] = -1.
        self.assertFalse(diagnostics(f)['closed_candidate'])
        self.assertFalse(diagnostics(abs(f))['closed_candidate'])

    def test_stationary_schwarzschild(self):
        o = SimpleNamespace(common=0., mf=1., chi=0.)
        m = Candidate(o, 'adm').metric
        dirs, _ = seed_mesh(64)
        errors = []
        for n in (14, 20):
            info, axis, f = next(evolve(m, o, [4.], n))
            self.assertTrue(info['closed_candidate'])
            self.assertLessEqual(info['peak_cfl'], info['cfl']+1e-12)
            result = compare(axis, f, 2*dirs)
            self.assertEqual(result['unresolved'], 0)
            errors.append(result['rms'])
        self.assertLess(errors[1], .04)
        self.assertLess(errors[1], errors[0])
        with self.assertRaises(ValueError):
            next(evolve(m, o, [4.], 15))

    def test_extreme_mass_ratio_pinch(self):
        ref = pinch.reference()
        for key, expected in dict(qc=2.22864, qs=2.67848, rs=1.76031, ts=-4.46048).items():
            self.assertAlmostEqual(ref[key], expected, delta=5e-6)
        for r in (20., 100.):
            measured = pinch.numerical(r, .1)
            for key in ('qc', 'qs', 'rs'):
                self.assertAlmostEqual(measured[key], ref[key], delta=1e-7)
        self.assertAlmostEqual(pinch.tail(ref['qs'], 20.), .13431, delta=1e-5)
