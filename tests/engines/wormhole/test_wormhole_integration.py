"""Offline, CPU-only product-level checks. Run with unittest discovery from repo root."""
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
SCENES = ("stars", "nebula", "wormhole")
WIDTH, HEIGHT, SAMPLES = 80, 48, 2


def finite_numbers(tree):
    """json.loads accepts the nonstandard constants NaN and Infinity by default."""
    if isinstance(tree, dict):
        return all(finite_numbers(v) for v in tree.values())
    if isinstance(tree, list):
        return all(finite_numbers(v) for v in tree)
    return not isinstance(tree, float) or math.isfinite(tree)


class StillProductTest(unittest.TestCase):
    def render(self, output):
        cmd = [sys.executable, "-m", "engines.wormhole.rendering.cli", "--scene", "all",
               "--width", str(WIDTH), "--height", str(HEIGHT),
               "--samples", str(SAMPLES), "--diagnostics", "--output", str(output)]
        result = subprocess.run(cmd, cwd=ROOT, text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, timeout=180)
        self.assertEqual(result.returncode, 0, result.stdout[-3000:])
        videos = [p.name for p in output.rglob("*")
                  if p.suffix.lower() in {".mp4", ".mkv", ".mov", ".avi", ".webm", ".gif"}]
        self.assertEqual(videos, [], "Still render must not produce movies")
        report = json.loads((output / "report.json").read_text(encoding="utf-8"))
        self.assertTrue(finite_numbers(report), "invalid diagnostic value")
        self.assertEqual(report["schema"], 1)
        self.assertEqual((report["width"], report["height"], report["samples_per_axis"]),
                         (WIDTH, HEIGHT, SAMPLES))
        images = {}
        for name in SCENES:
            with self.subTest(scene=name):
                self.assertIn(name, report["scenes"])
                png = output / (name + ".png")
                self.assertEqual(hashlib.sha256(png.read_bytes()).hexdigest(),
                                 report["scenes"][name]["sha256"])
                with np.load(output / (name + ".npz"), allow_pickle=False) as diag:
                    linear = diag["linear_hdr"]
                    self.assertEqual(linear.shape, (HEIGHT, WIDTH, 3))
                    self.assertTrue(np.isfinite(linear).all() and (linear >= 0).all())
                    if name == "wormhole":
                        coverage = diag["coverage"]
                        self.assertTrue(np.all((0 <= coverage) & (coverage <= 1)))
                        np.testing.assert_allclose(coverage.sum(axis=-1), 1., atol=2e-7)
                        self.assertTrue(np.all(diag["status"] == 0))
                        np.testing.assert_allclose(np.linalg.norm(diag["direction"], axis=-1),
                                                   1., atol=2e-7)
                with Image.open(png) as im:
                    self.assertEqual(im.format, "PNG")
                    self.assertEqual(im.size, (WIDTH, HEIGHT))
                    self.assertEqual(im.mode, "RGB")
                    rgb = np.asarray(im).copy()
                self.assertGreater(np.ptp(rgb.max(axis=-1)).item(), 0, "flat frame")
                self.assertLess(float((rgb.min(axis=-1) == 255).mean()), .05, "whiteout")
                images[name] = rgb
        self.assertEqual(len(images), 3)
        for i, name in enumerate(SCENES):
            for other in SCENES[:i]:
                self.assertFalse(np.array_equal(images[name], images[other]),
                                 f"{name} and {other} are duplicates")
        hole = report["scenes"]["wormhole"]
        branches = hole["universes"]
        for key in ("-1", "1"):
            self.assertGreater(branches[key], 0, "missing a visible asymptotic region")
        self.assertEqual(branches.get("0", 0), 0, "unresolved rays in default fixture")
        self.assertEqual(sum(branches.values()), sum(hole["ray_status"].values()))
        self.assertGreaterEqual(sum(branches.values()), WIDTH * HEIGHT * SAMPLES**2)
        n_refined = hole["refined_pixels"]
        expected = (WIDTH * HEIGHT - n_refined) * SAMPLES**2 + n_refined * report["config"]["refine"]**2
        self.assertEqual(hole["sample_rays"], expected)
        self.assertEqual(hole["ray_status"].get("0"), expected)
        self.assertLess(hole["max_null_error"], 1.e-8)
        return images

    def test_three_stills_are_repeatable(self):
        # Independent processes, not an in-memory replay; compare decoded pixels,
        # not PNG metadata or nondeterministic elapsed times.
        with tempfile.TemporaryDirectory() as tmp:
            first = self.render(Path(tmp) / "one")
            second = self.render(Path(tmp) / "two")
            for name in SCENES:
                with self.subTest(scene=name):
                    np.testing.assert_array_equal(first[name], second[name])


class IndependentReferenceTest(unittest.TestCase):
    def test_preexisting_signed_distance_prototype(self):
        # Frozen using tools/wormhole/model.py::reference in the Windows
        # prototype, DOP853, theta=pi/2, phi=0, direction=(x,-z,y).
        # The prototype returns E at unit camera frequency: g=1/E.
        from engines.wormhole.physics import trace
        cases = [
            (1.85, .12, -.1, [-1., .15, -.18], -1,
             [.390389246087, .512891249290, -.764551373644], 1.112027070432),
            (1.85, .12, -.1, [-1., .92, .35], 1,
             [-.992849794280, .101000111261, -.063625965790], 1.113795688362),
            (-1., .13, .15, [1., -.15, -.21], 1,
             [.226191242271, -.678457156891, -.698951649389], 1.131962645487),
            (0., .15, 0., [-.5, .5, .5], -1,
             [-.003520610823, .742136252345, .670239799068], 1.209489773976),
            (2.5, 0., 0., [-1., -.8, .12], 1,
             [-.938499099584, -.341461607532, .051219241130], 1.),
        ]
        for l, spin, beta, n, branch, xyz, g in cases:
            with self.subTest(l=l, spin=spin, direction=n):
                ray = trace(n, l=l, spin=spin, beta=beta)
                self.assertEqual(int(ray.status), 0)
                self.assertEqual(int(ray.universe), branch)
                np.testing.assert_allclose(ray.direction, xyz, rtol=0., atol=2e-7)
                self.assertAlmostEqual(float(ray.g), g, delta=1e-10)

    def test_camera_and_finite_pixel_weights(self):
        from engines.wormhole.rendering.cli import View, footprint_flags, wormhole

        class TwoColors:
            def sample(self, direction, universe, **options):
                return np.column_stack((universe == -1, universe == 1,
                                        np.ones_like(universe))).astype(float)

        w, h = 40, 24
        view = View((-1, 0, 0), 90.)
        rays = view.rays(np.array([w/2, w, w/2]), np.array([h/2, h/2, 0]), w, h)
        np.testing.assert_allclose(rays[0], [-1., 0., 0.], atol=1e-14)
        np.testing.assert_allclose(rays[1], [-2**-.5, 2**-.5, 0.], atol=1e-14)
        self.assertGreater(rays[2, 2], 0.)
        # Identical directions can still lie on different ending sheets.
        branches = np.array([[1, 1, -1, -1]])
        same = np.broadcast_to(np.array([1., 0., 0.]), (1, 4, 3))
        np.testing.assert_array_equal(footprint_flags(same, branches, .1),
                                      [[False, True, True, False]])
        args = SimpleNamespace(width=w, height=h, samples=1, refine=3, warp_deg=15.,
                               l=1.85, spin=.12, beta=-.1, metric="teo",
                               radiance="rgb", no_nebula=False, star_sigma=.0013,
                               dneg_half_length=.5, dneg_width=.05)
        frame, stats, diag = wormhole(TwoColors(), args, view)
        self.assertGreater(stats["refined_pixels"], 0)
        self.assertLess(stats["refined_pixels"], w*h)
        np.testing.assert_allclose(frame[..., :2], diag["coverage"][..., :2], atol=1e-7)
        np.testing.assert_allclose(frame[..., :2].sum(axis=-1), 1., atol=1e-7)
        np.testing.assert_allclose(frame[..., 2], 1., atol=1e-7)
        self.assertTrue(np.any((frame[..., 0] > 0) & (frame[..., 0] < 1)))


if __name__ == "__main__":
    unittest.main()
