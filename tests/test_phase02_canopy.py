"""The single-glass canopy is a film option, never an input to ray tracing."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from beyond.render import parse, scope
from beyond.timeline import read_config
from cinematic.beyond_the_horizon import cockpit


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

    @unittest.skipUnless(os.getenv("RCR_TEST_CANOPY"), "set RCR_TEST_CANOPY to a Cycles atlas")
    def test_unbroken_aperture(self):
        sky = np.zeros((270, 480, 3), np.float32)
        for yaw in (-64, -32, 0, 32, 64):
            for pitch in (0, 2, 3):
                state = dict(hfov_deg=112, yaw_deg=yaw, pitch_deg=pitch)
                plate, _ = cockpit.cabin_layers(os.environ["RCR_TEST_CANOPY"], state, sky)
                clear = plate[...,3] < .05
                self.assertTrue(clear[135].all())
                self.assertFalse(clear[0,240] or clear[-1,240])
                self.assertGreater(clear.mean(), .60)
                if yaw == 0:
                    self.assertTrue(.75 < clear.mean() < .87)
