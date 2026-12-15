"""Check gaze timing, shell alignment and cache separation from the legacy cut."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from engines.kerr_infall.physics import solve_worldline
from productions.beyond_the_horizon.render import parse, scope
from productions.beyond_the_horizon.timeline import CONFIG, camera_angles, frame_state, read_config
from productions.beyond_the_horizon.composition.cockpit import _angles
from engines.kerr_infall.backends import perspective

NATURAL = CONFIG.with_name("natural_gaze.json")


class NaturalGaze(unittest.TestCase):
    def setUp(self):
        self.cfg = read_config(NATURAL)
        self.cam = self.cfg["camera"]

    def test_new_optics_not_new_worldline(self):
        old = read_config()
        self.assertEqual(old, self.cfg | {"camera": old["camera"]})
        self.assertEqual(old["camera"]["hfov_deg"], self.cam["hfov_deg"])
        self.assertNotEqual(scope(parse([]), old), scope(parse([]), self.cfg))
        w = solve_worldline(**old["worldline"])
        for i in (360, 408, 624, 768, 840, 1079):
            a, b = (frame_state(w, cfg, 24, i) for cfg in (old, self.cfg))
            for key in ("proper_time_M", "radius", "position", "tetrad", "horizon_status"):
                np.testing.assert_equal(a[key], b[key])
            np.testing.assert_allclose([b["yaw_deg"], b["pitch_deg"]],
                                       camera_angles(self.cam, i/24))

    def test_settle_horizon_and_cadence(self):
        for t, yaw in ((18.15, -66), (19, -64), (33.95, 65.6), (35, 64)):
            self.assertAlmostEqual(camera_angles(self.cam, t)[0], yaw)
        for fps in (12, 24):
            samples = np.array([camera_angles(self.cam, i/fps) for i in range(45*fps)])
            np.testing.assert_array_equal(samples[23*fps:29*fps+1], 0.)
            self.assertLess(np.max(np.abs(np.diff(samples[:, 0])))*fps, 36.1)
            self.assertLess(np.max(np.abs(samples[:, 1])), 3.11)
        for axis, keys in enumerate((self.cam["tracks"]["yaw"], self.cam["tracks"]["pitch"])):
            for t, angle, _ in keys[1:-1]:
                for dt in (-1e-4, 0, 1e-4):
                    self.assertLess(abs(camera_angles(self.cam, t+dt)[axis] - angle), 1e-8)

    def test_same_directions_on_glass_and_sky(self):
        # Compare all pixels on both projected grids, not just the central ray.
        for t in (15, 17.65, 18.15, 26, 31.90, 33.95, 38):
            yaw, pitch = camera_angles(self.cam, t)
            fov = self.cam["hfov_deg"]
            lon, lat = _angles(72, 128, fov, pitch)
            a, b = lon*2*np.pi + np.radians(yaw), lat*np.pi/2
            shell = np.stack((np.sin(a)*np.cos(b), np.sin(b), np.cos(a)*np.cos(b)), -1)
            sky = perspective(128, 72, fov, yaw, pitch)
            self.assertLess(np.max(np.abs(shell - sky)), 1e-6)

    def test_invalid_warp_rejected(self):
        self.cam["tracks"]["yaw"][1][-1] = 1.2
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"broken.json"
            path.write_text(json.dumps(self.cfg), encoding="utf-8")
            with self.assertRaises(ValueError):
                read_config(path)
