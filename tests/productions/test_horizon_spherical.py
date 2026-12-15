"""Verify the pressure shell independently of Blender and the movie camera."""
import json
import os
from pathlib import Path
import unittest

import numpy as np

from assets.spacecraft.spherical_canopy import CENTRE, RADIUS, WALL, shell_mesh
from productions.beyond_the_horizon.render import parse, scope
from productions.beyond_the_horizon.timeline import read_config
from productions.beyond_the_horizon.composition import cockpit


class Sphere(unittest.TestCase):
    def test_concentric_shell_and_sealed_edges(self):
        points, faces = shell_mesh()
        coords = np.asarray(points) - CENTRE
        half = len(points)//2
        self.assertGreaterEqual(len(np.unique(coords[:half, 2])), 50)
        radii = np.linalg.norm(coords, axis=1)
        np.testing.assert_allclose(radii[:half], RADIUS, atol=1e-12, rtol=0)
        np.testing.assert_allclose(radii[half:], RADIUS-WALL, atol=1e-12, rtol=0)
        # Every shared edge must be traversed once in each direction.
        directed = {(a,b) for f in faces for a,b in zip(f, f[1:]+f[:1])}
        self.assertEqual(len(directed), 4*len(faces))
        self.assertTrue(all((b,a) in directed for a,b in directed))

    def test_physics_scope(self):
        config = read_config()
        sphere = parse(["--cabin", "spherical"])
        self.assertEqual(parse([]).cabin, "three-port")
        for design in ("panoramic", "three-port"):
            self.assertEqual(scope(sphere, config), scope(parse(["--cabin", design]), config))

    @unittest.skipUnless(os.getenv("RCR_TEST_SPHERE"), "set RCR_TEST_SPHERE to a Cycles atlas")
    def test_aperture(self):
        folder = Path(os.environ["RCR_TEST_SPHERE"])
        settings = json.loads((folder/"transfer.json").read_text())["settings"]
        self.assertEqual(settings["design"], "spherical")
        sky = np.zeros((270,480,3), np.float32)
        for yaw in (-66, -43, 0, 43, 66):
            for pitch in (-1.8, 0, 3.1):
                state = dict(yaw_deg=yaw, pitch_deg=pitch, hfov_deg=112.)
                plate, _ = cockpit.cabin_layers(folder, state, sky)
                clear = plate[...,3] < .05
                self.assertTrue(clear[135].all())
                self.assertFalse(clear[0,240] or clear[-1,240])
                self.assertGreater(clear.mean(), .82)
                self.assertGreater(clear.sum(axis=0).min(), 180)
