"""Deterministic CPU regression; no video, external services or catalog needed."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np
from numpy.testing import assert_allclose

from engines.wormhole.physics import OK, TRAPPED, equatorial_transit, tetrad, trace


class GeodesicTests(unittest.TestCase):
    def test_analytic_radial_and_nonradial(self):
        for j in (-.25, 0., .25):
            assert_allclose(equatorial_transit(j, 0.), [12, 12, 24*j/np.sqrt(37)],
                            atol=2e-10, rtol=0)
        for j, expected in [
            (0., (12.605741436874, 12.605741436874, 1.902402184269)),
            (.25, (14.206352403736, 13.161487768796, 4.051857797446)),
            (-.25, (11.889909373421, 12.442662025823, .523597549468))]:
            assert_allclose(equatorial_transit(j, .6), expected, atol=2e-10, rtol=0)
            assert_allclose(equatorial_transit(-j, -.6), expected*np.array([1,1,-1]),
                            atol=2e-10, rtol=0)

    def test_sides_and_symmetry(self):
        n = np.array([[-1.,0,0], [1.,0,0], [-.1, .6, .2], [-1., .14, .05]])
        v = trace(n, l=2.0, spin=.12)
        self.assertEqual(v.universe.tolist(), [-1, 1, 1, -1])
        # Source longitude of a past-directed radial transit: negative drag.
        ang = -.24 * (1 + 2/np.sqrt(5))
        assert_allclose(v.direction[0], [np.cos(ang), np.sin(ang), 0], atol=1e-11)
        reflected = trace(n * [-1, 1, 1], l=-2.0, spin=.12)
        assert_allclose(reflected.direction, v.direction, atol=1e-10)
        assert_allclose(reflected.universe, -v.universe)
        flipped = trace(n*[1, -1, 1], l=2.0, spin=-.12)
        assert_allclose(flipped.direction, v.direction * [1,-1,1], atol=1e-10)
        assert_allclose(flipped.g, v.g)

    def test_tetrad_and_sr_frequency(self):
        l, j = 1.5, .12
        r = np.hypot(l, 1.)
        w = 2*j/r**3
        metric = np.diag([-1 + (w*r)**2, 1., r*r, r*r])
        metric[0, 3] = metric[3, 0] = -w*r*r
        e = tetrad(l, j, [.23, -.48, .34])
        assert_allclose(e@metric@e.T, np.diag([-1.,1.,1.,1.]), atol=1e-13)
        assert_allclose(trace([[1,0,0],[-1,0,0]], beta=.6, model="ellis").g,
                        [2., .5], atol=1e-14)
        with self.assertRaises(ValueError):
            trace([1,0,0], beta=1.)

    def test_critical_and_limits(self):
        self.assertEqual(trace([0, 1, 0], l=0., model='ellis').status, TRAPPED)
        l = 2.
        c = np.array([.9999, 1.0001])/np.hypot(1, l)
        n = np.stack([-np.sqrt(1-c*c), c, np.zeros_like(c)], axis=-1)
        v = trace(n, l=l, model='ellis', tol=1e-9)
        self.assertEqual(v.universe.tolist(), [-1, 1])
        ref = trace(n, l=l, model='ellis', reference=True, tol=1e-10)
        assert_allclose(v.direction, ref.direction, atol=2e-7)

    def test_separated_vs_dop853(self):
        n = np.random.default_rng(7321).normal(size=(64,3))
        for l in (0., -2.5):
            args = dict(l=l, spin=.12, beta=[.25, .12, -.04], tol=1e-9)
            base = trace(n, reference=True, **args)
            out = trace(n, chunk=5, **args)
            self.assertTrue(np.all(out.status == OK))
            self.assertLess(np.max(base.null_error), 1e-8)
            np.testing.assert_array_equal(out.universe, base.universe)
            assert_allclose(out.direction, base.direction, atol=1e-7)
            assert_allclose(np.linalg.norm(out.direction,axis=-1), 1, atol=1e-12)

    def test_dneg_fig7_and_signed_reference(self):
        # R01 Fig 7: change 2a at fixed camera-mouth distance.
        # A crossing gains the exact cylinder angular increment; a returning
        # ray does not sample the cylinder at all.
        n = [[-1., .07, 0.], [-1., .26, 0.], [-1., .8, .12]]
        base = trace(n, model='dneg', half_length=.005, l=6.255, tol=2e-8)
        self.assertEqual(base.universe.tolist(), [-1, 1, 1])
        for a in (.5, 5.):
            result = trace(n, model='dneg', half_length=a, l=6.25+a, tol=2e-8)
            np.testing.assert_array_equal(result.universe, base.universe)
            assert_allclose(result.direction[1:], base.direction[1:], atol=1e-8)
            self.assertGreater(np.linalg.norm(result.direction[0]-base.direction[0]), .1)
        for l in (-.3, 0., 1.85):
            rng = np.random.default_rng(429)
            x = rng.normal(size=(15,3))
            x[:,0] = np.where(x[:,0] < 0, -1., 1.)
            kwargs = dict(model='dneg', l=l, tol=2e-8)
            out, ref = trace(x, **kwargs), trace(x, reference=True, **kwargs)
            np.testing.assert_array_equal(out.universe, ref.universe)
            self.assertLess(np.max(ref.null_error), 1.e-8)
            assert_allclose(out.direction, ref.direction, atol=1.e-7, rtol=0)

    def test_optional_v1_equatorial_reference(self):
        # The untracked V1 is NOT shipped. In the original cloud checkout,
        # this is a read-only snapshot of the owner's Windows model.py.
        path = Path(__file__).resolve().parents[3] / 'runtime/v2-windows-prototype/tools/wormhole/model.py'
        if not path.exists():
            self.skipTest('optional user V1 reference checkout not present')
        spec = importlib.util.spec_from_file_location('v1_wormhole_model', path)
        model = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(model)
        n = np.random.default_rng(20261214).normal(size=(64, 3))
        n[:, 0] = -abs(n[:, 0])
        n[:, 1:] *= .5
        for beta in (0., -.24):
            cam = model.Camera(1.85, np.pi/2, 0., beta)
            out = trace(n, l=1.85, spin=.12, beta=beta, tol=1e-9)
            # V1 uses radial, +theta, +phi. Its energy is 1/g.
            v1 = [model.reference(cam, [x, -z, y], .12) for x, y, z in n]
            regions, xyz, energy, residual = zip(*v1)
            np.testing.assert_array_equal(out.universe, regions)
            self.assertLess(np.max(np.linalg.norm(out.direction-xyz, axis=-1)), 1e-8)
            assert_allclose(out.g, 1/np.array(energy), atol=1e-12, rtol=0)
            self.assertLess(max(residual), 1e-8)


if __name__ == "__main__":
    unittest.main()
