import json
from pathlib import Path
import unittest

from productions.cold_blue.rendering.cold import SELECTION, skyfield
from productions.cold_blue.rendering.cold_hpc import load


class ColdBlue(unittest.TestCase):
    def test_camera_and_catalog(self):
        poses = load(SELECTION.with_name("camera-poses.json"))
        self.assertEqual(set(poses), set(range(600)))
        self.assertAlmostEqual(poses[336][0], 0.)
        for k, record in json.loads(SELECTION.read_text()).items():
            self.assertEqual(skyfield().fields[int(k)].tree.n, record["kept"]+record["illumination"])
