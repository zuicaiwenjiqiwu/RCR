"""The single-glass canopy is a film option, never an input to ray tracing."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from productions.beyond_the_horizon.render import parse, scope
from productions.beyond_the_horizon.timeline import read_config
from productions.beyond_the_horizon.composition import cockpit


class Canopy(unittest.TestCase):
    def test_physics_unchanged(self):
        cfg = read_config()
        old = parse(["--mode", "single"])
        new = parse(["--mode", "single", "--cabin", "panoramic"])
        self.assertEqual(old.cabin, "three-port")
        self.assertEqual(new.cabin, "panoramic")
        self.assertEqual(scope(old, cfg), scope(new, cfg))

    def test_switch_and_repair_cache(self):
        def bake(cmd, **kwargs):
            out = Path(cmd[cmd.index("--output")+1])
            for name in cockpit.PASSES:
                self.assertTrue(cockpit.cv2.imwrite(str(out / (name+".exr")),
                                np.zeros((64, 256, 4), np.float32)))

        with tempfile.TemporaryDirectory() as tmp, patch.object(
                cockpit.subprocess, "run", side_effect=bake) as run:
            def prepare(design):
                return cockpit.prepare_cabin(tmp, width=256, samples=1, design=design)
            with self.assertRaises(ValueError):
                prepare("invalid")
            cockpit.prepare_cabin(tmp, width=256, samples=1)
            prepare("three-port")
            self.assertEqual(run.call_count, 1)
            self.assertIn(str(cockpit.DESIGNS["three-port"]), run.call_args.args[0])
            path = prepare("panoramic")
            prepare("panoramic")
            self.assertEqual(run.call_count, 2)
            self.assertIn(str(cockpit.DESIGNS["panoramic"]), run.call_args.args[0])
            (path/"right.exr").write_bytes(b"truncated")
            prepare("panoramic")
            prepare("three-port")
            self.assertEqual(run.call_count, 4)
            prepare("spherical")
            prepare("spherical")
            self.assertEqual(run.call_count, 5)
            self.assertIn(str(cockpit.DESIGNS["spherical"]), run.call_args.args[0])
            prepare("panoramic")
            self.assertEqual(run.call_count, 6)

    @unittest.skipUnless(os.getenv("RCR_TEST_CANOPY"), "set RCR_TEST_CANOPY to a Cycles atlas")
    def test_unbroken_aperture(self):
        sky = np.zeros((270, 480, 3), np.float32)
        for yaw in (-66, -64, -32, 0, 32, 64, 66):
            for pitch in (-1.8, 0, 2, 3.1):
                state = dict(hfov_deg=112, yaw_deg=yaw, pitch_deg=pitch)
                plate, _ = cockpit.cabin_layers(os.environ["RCR_TEST_CANOPY"], state, sky)
                clear = plate[...,3] < .05
                self.assertTrue(clear[135].all())
                self.assertFalse(clear[0,240] or clear[-1,240])
                self.assertGreater(clear.mean(), .74)
                self.assertGreaterEqual(clear.sum(axis=0).min(), 140)
                if yaw == 0:
                    self.assertTrue(.75 < clear.mean() < .88)

    @unittest.skipUnless(os.getenv("RCR_TEST_CANOPY"), "set RCR_TEST_CANOPY to a Cycles atlas")
    def test_old_frame_213_smooth_mid_turn(self):
        # Freeze the original pose, not frame 213 of any future camera track.
        state = dict(hfov_deg=112, yaw_deg=-57.375, pitch_deg=2.689453125)
        sky = np.zeros((270, 480, 3), np.float32)
        plate, _ = cockpit.cabin_layers(os.environ["RCR_TEST_CANOPY"], state, sky)
        alpha = plate[..., 3]
        self.assertGreaterEqual((alpha < .05).sum(axis=0).min(), 148)
        # 20px second differences measure the visible kink. Exclude corners
        # where the projection may intersect the top/bottom of the screen.
        height = (1-alpha).sum(axis=0)
        bend = height[120:280] + height[160:320] - 2*height[140:300]
        self.assertLess(np.abs(bend).max(), 7.)


    @unittest.skipUnless(os.getenv("RCR_TEST_CANOPY"), "set RCR_TEST_CANOPY to a Cycles atlas")
    def test_natural_gaze_frame_208_opens_both_edges(self):
        state = dict(hfov_deg=112, yaw_deg=-65.1370848767, pitch_deg=3.0786838927)
        sky = np.zeros((270, 480, 3), np.float32)
        plate, _ = cockpit.cabin_layers(os.environ["RCR_TEST_CANOPY"], state, sky)
        clear = plate[..., 3] < .05
        rows = np.flatnonzero(clear[:, 210])
        self.assertLessEqual(rows[0], 66)  # before: 74
        self.assertGreaterEqual(rows[-1], 226)  # before: 218
        self.assertGreaterEqual(clear.sum(axis=0).min(), 160)  # before: 145
