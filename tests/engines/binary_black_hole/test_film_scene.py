"""E43, E44, E47 invariants, including the actual normalized GPU launch convention."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.io import wavfile

from engines.binary_black_hole.physics.candidates import Candidate
from engines.binary_black_hole.physics.orbit import Orbit
from experiments.binary_black_hole.film_scene import (
    TIMES, SECONDS, camera, frame_at, time_at, background, overlay, soundtrack)
from experiments.binary_black_hole.film_scene.strain import SAMPLE, _waveform


class FilmScene(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.orbit = Orbit(SAMPLE)
        cls.wide = Candidate(cls.orbit, "adm", start=-12.)

    def test_film_clock(self):
        np.testing.assert_allclose(time_at(SECONDS), TIMES)
        self.assertTrue(np.all(np.diff(time_at(np.linspace(0, 40, 961))) > 0))
        for invalid in (-1, 40.01, np.nan):
            with self.assertRaises(ValueError):
                time_at(invalid)

    def test_track_and_energy(self):
        for start in (-8., -12.):
            model = Candidate(self.orbit, "adm", start=start)
            for t in np.r_[TIMES, time_at(np.linspace(0, 40, 31))]:
                pos, basis, _ = frame_at(model, t)
                self.assertLess(np.linalg.norm(pos), 16.)
                g = model.metric(t, pos)
                np.testing.assert_allclose(basis @ g @ basis.T,
                                           np.diag([-1., 1., 1., 1.]), atol=1e-13, rtol=0)
                # Reconstruct future null covector independently from stored spatial p.
                y = camera(model, t, 16)
                p = y[..., 3:6]*np.exp(y[..., 6:])
                inv = np.linalg.inv(g)
                a, b = inv[0, 0], p @ inv[1:, 0]
                c = np.einsum("...i,ij,...j->...", p, inv[1:, 1:], p)
                p0 = (-b + np.sqrt(b*b-a*c))/a
                energy = -(p0*basis[0, 0] + p @ basis[0, 1:])
                np.testing.assert_allclose(energy, 1., atol=2e-14, rtol=0)

    def test_sparse_offsets(self):
        y, x = np.array([0, 5, 6]), np.array([6, 1, 3])
        part = camera(self.wide, 898., 16, .25, -.25, y, x)
        full = camera(self.wide, 898., 16, .25, -.25)
        np.testing.assert_array_equal(part, full[y, x])
        with self.assertRaises(ValueError):
            camera(self.wide, 898., 16, .51, -.25)

    def test_sphere_is_not_screen_space(self):
        v = np.full((7, 18), np.nan)
        v[:3, 13:16] = [[16., 1e-12, 0.], [16., -1e-12, 0.], [0., 16., 0.]]
        s = np.array([1, 1, 1, 0, 4, 5, 6])
        result = background(v, s)
        np.testing.assert_array_equal(result[3:], 0.)
        np.testing.assert_allclose(result[0], result[1], atol=1e-8)
        self.assertGreater(np.linalg.norm(result[0]-result[2]), 1e-6)
        np.testing.assert_array_equal(result[::-1], background(v[::-1], s[::-1]))
        with self.assertRaises(ValueError):
            background(v, np.ones_like(s))

    def test_et_wave_and_overlay(self):
        h, _, peak = _waveform()
        self.assertAlmostEqual(peak, 1003.341362638604)
        self.assertAlmostEqual(abs(h(peak)), 1.)
        a = overlay(0., 480, 270)
        self.assertEqual(a.shape, (270, 480, 4))
        self.assertEqual(a.dtype, np.uint8)
        self.assertEqual(a[:180, :, 3].max(), 0)
        self.assertTrue(np.any(a != overlay(28., 480, 270)))

    def test_sonification(self):
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp)/"nr.wav"
            report = soundtrack(dst)
            rate, audio = wavfile.read(dst)
            self.assertEqual(rate, 48000)
            self.assertEqual(audio.shape, (rate*40, 2))
            self.assertEqual(abs(audio).max(), report["peak_pcm"])
            self.assertLess(report["peak_pcm"], 32767)
            np.testing.assert_array_equal(audio[[0, -1]], 0)
