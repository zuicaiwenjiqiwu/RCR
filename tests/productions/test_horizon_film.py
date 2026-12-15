"""T07／T10 contract tests; optionally set RCR_TEST_CELL to a baked atlas for real optics QA."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import wave

import numpy as np

from productions.beyond_the_horizon.composition.cockpit import _irradiance, _angles, cabin_layers
from productions.beyond_the_horizon.composition.film import composite, audio, cv2


class Film(unittest.TestCase):
    def test_orientation(self):
        pano = np.zeros((48,96,3),np.float32)
        pano[20:28,23:33,:] = .2
        front, left, right = _irradiance(pano,None)
        self.assertGreater(left[2],front[2])
        self.assertGreater(front[1],right[1])
        x,y = _angles(301,501,84.,0.)
        self.assertAlmostEqual(x[150,250],0)
        self.assertAlmostEqual(y[150,250],0)
        self.assertGreater(y[0,250],0)
        self.assertGreater(x[150,-1],0)

    def test_film(self):
        with TemporaryDirectory() as tmp:
            sky = np.full((90,160,3),.021,np.float32)
            state = dict(time_s=5.,proper_time_s=11,radius=5,tidal_gradient_s2=.0004,
                         horizon_status='outside',time_to_horizon_s=181.)
            frame = composite(sky,state,cabin=False,layers=tmp)
            self.assertEqual(frame.shape,sky.shape)
            self.assertEqual(frame.dtype,np.uint8)
            np.testing.assert_equal(cv2.imread(str(Path(tmp)/'sky.exr'),-1)[:,:,::-1],sky)
            np.testing.assert_equal(sky,np.full_like(sky,.021))
            for file in ['graded.png','cabin.exr','lighting.exr','glass.exr','credits.png','hud.png']:
                self.assertTrue((Path(tmp)/file).exists())
            self.assertRaises(ValueError,composite,sky*np.nan,state,cabin=False)

    def test_audio(self):
        with TemporaryDirectory() as tmp:
            path = audio(Path(tmp)/'score.wav',duration=2,crossing=1)
            with wave.open(str(path)) as wav:
                self.assertEqual((wav.getnchannels(),wav.getnframes(),wav.getframerate()),(2,96000,48000))
                pcm = np.frombuffer(wav.readframes(96000),dtype='<i2')
                self.assertLess(np.abs(pcm.astype(int)).max(),32767)
                self.assertGreater(pcm.max(),100)
                self.assertEqual(pcm[-1],0)

    @unittest.skipUnless(os.getenv("RCR_TEST_CELL"), "optional Cycles integration")
    def test_transmission(self):
        for yaw in [-64,0,64]:
            sky = np.full((270,480,3),.12,np.float32)
            optics = dict(hfov_deg=84.,yaw_deg=yaw,pitch_deg=3.)
            dark = np.zeros((128,256,3),np.float32)
            plate, light = cabin_layers(os.environ["RCR_TEST_CELL"],optics,sky,dark)
            self.assertLess(plate[135,240,3],.01)
            self.assertGreater((1.-plate[...,3]).mean(),.43)
            self.assertLess(light.max(),.0001)
            _, lit = cabin_layers(os.environ["RCR_TEST_CELL"],optics,sky,dark+.16)
            self.assertGreater(lit.max(),.025)
            self.assertTrue(np.isfinite(lit).all())


if __name__ == "__main__":
    unittest.main()
