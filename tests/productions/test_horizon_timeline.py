import unittest
import math

from productions.beyond_the_horizon.timeline import read_config, proper_time, gaze, anchors, proof_indices


class TestTiming(unittest.TestCase):
    def test_shape_and_crossing(self):
        cfg = read_config()
        self.assertEqual(len(proof_indices(cfg, 24)), 15)
        self.assertEqual(cfg["duration_s"] * cfg["profiles"]["test"]["fps"], 1080)
        for h, end in ((10., 10.77), (2., 15.), (10., 10.001)):
            def clock(t):
                return proper_time(t, 26, 45, h, end)
            self.assertEqual((clock(0), clock(26), clock(45)), (0, h, end))
            values = [clock(i / 24) for i in range(1081)]
            self.assertTrue(all(a < b for a, b in zip(values, values[1:])))
            self.assertLess(abs(clock(26 + 1e-5) + clock(26 - 1e-5) - 2*h), 1e-9)
        with self.assertRaises(ValueError):
            proper_time(46, 26, 45, 2, 10)

    def test_gaze_and_anchors(self):
        keys = read_config()["camera"]["keyframes"]
        for t, yaw, pitch in keys:
            self.assertEqual(gaze(keys, t), [yaw, pitch])
        for t in (14, 19, 23, 29, 35, 39):
            self.assertLess(math.dist(gaze(keys, t-1e-4), gaze(keys, t+1e-4)), 1e-7)
        self.assertEqual(anchors(539, 540, 12), (539, 539, 0))
        self.assertEqual(anchors(6, 540, 12), (0, 12, .5))
        self.assertEqual(anchors(123, 540, 1), (123, 123, 0))
