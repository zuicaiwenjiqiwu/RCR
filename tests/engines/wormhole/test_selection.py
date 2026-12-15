import json
from pathlib import Path
import unittest

import numpy as np
from engines.wormhole.sky import Sky


class SkyOptions(unittest.TestCase):
    def test_empty_sky_and_lamp(self):
        dark = Sky(fractions=(0., 0.), illumination=False, haze=False, nebula_sides=(False,False))
        self.assertEqual(dark.fields[-1].tree.n, 0)
        np.testing.assert_array_equal(dark.sample(np.eye(3), 1), np.zeros((3,3)))
        lamp = Sky(fractions=(0., 0.))
        self.assertEqual(lamp.fields[-1].tree.n, 1)
        self.assertEqual(lamp.fields[1].tree.n, 0)

    def test_selection_consistency(self):
        path = Path(__file__).resolve().parents[3]/"experiments/wormhole/cold_nebula/selection_10.json"
        selection = json.loads(path.read_text())
        sky = Sky(selection=selection, fractions=(.1,.1))
        self.assertEqual(sky.fields[-1].tree.n,542)
        with self.assertRaises(ValueError):
            Sky(selection=selection, fractions=(.2,.2))
        selection["1"]["kept_indices"][0] = -1
        with self.assertRaises(ValueError):
            Sky(selection=selection)
