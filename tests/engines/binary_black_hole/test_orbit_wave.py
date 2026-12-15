"""Round C regression tests, no downloads. Set RCR_CB_NPZ to include a real CB run."""
import os
import unittest

import numpy as np

from engines.binary_black_hole.trajectories.providers import TrajectoryProvider, SAMPLE
from engines.binary_black_hole.waveform.ffi import integrate, frequency, taper
from engines.binary_black_hole.physics.candidates import Candidate


class ProviderTests(unittest.TestCase):
    def check_state(self, provider):
        t, eps = 300., .001
        v = (provider.state(t+eps).position-provider.state(t-eps).position)/(2*eps)
        np.testing.assert_allclose(v, provider.state(t).velocity, atol=2e-9)
        g = Candidate(provider, model="adm").raw(t, [6., 2., 1.])
        self.assertLess(np.linalg.det(g), 0.)
        for bad in [provider.domain[0]-.1, provider.domain[1]+.1, np.nan]:
            with self.assertRaises(ValueError):
                provider.state(bad)

    def test_providers(self):
        et, pn = TrajectoryProvider("et"), TrajectoryProvider("pn15")
        for a in [et, pn]:
            self.check_state(a)
        np.testing.assert_allclose(et.state(450).position, pn.state(450).position)
        self.assertAlmostEqual(et.state(450).x, pn.state(450).x)
        with self.assertRaises(ValueError):
            TrajectoryProvider("cb4")

    @unittest.skipUnless(os.getenv("RCR_CB_NPZ"), "Requires verified CBwaves archive rebuild")
    def test_raw_cb(self):
        cb = TrajectoryProvider("cb4", os.environ["RCR_CB_NPZ"])
        self.check_state(cb)
        et = TrajectoryProvider("et")
        self.assertAlmostEqual(cb.state(450).phase, et.state(450).phase)
        self.assertAlmostEqual(cb.state(450).omega, et.state(450).omega, places=11)
        self.assertGreater(cb.domain[1], 550.)
        self.assertLess(cb.domain[1], 800.)


class WaveTests(unittest.TestCase):
    def test_two_helicities_and_subcutoff(self):
        t = 2*np.pi*np.arange(1024)/1024
        a, b, low = np.exp(-11j*t), .3j*np.exp(7j*t), .1*np.exp(1j*t)
        h = integrate(t, -121*a-49*b-low, 2.)
        np.testing.assert_allclose(h, a+b+low/4, atol=2.e-12, rtol=0)
        np.testing.assert_allclose(frequency(t, a)[1:-1], 11., atol=1e-10)

    def test_bad_sampling(self):
        t = np.arange(128.)
        for s, cut in [(t, 0.), (t, 4.), (t[::-1], .2), (t**2, .2)]:
            with self.assertRaises(ValueError):
                integrate(s, t, cut)

    def test_et_wave(self):
        with np.load(SAMPLE) as data:
            t, x, y = data["psi4"].T
        p = x+1j*y
        self.assertEqual(len(p), 3088)
        h = integrate(t, p, .04, taper(t))
        self.assertAlmostEqual(t[np.argmax(abs(h))], 1003.34136, places=4)
        dd = np.gradient(np.gradient(h, t), t)
        sel = (t >= 320) & (t <= 1060)
        self.assertLess(np.linalg.norm((dd-p)[sel])/np.linalg.norm(p[sel]), .03)
