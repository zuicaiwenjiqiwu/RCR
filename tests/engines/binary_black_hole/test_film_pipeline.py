"""Contract checks for resumable exports and the no-false-capture film composite."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from experiments.binary_black_hole.film_pipeline import run


class FilmPipeline(unittest.TestCase):
    def test_resume_needs_same_manifest_and_unchanged_png(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d)
            image=Image.new("RGB",(32,18))
            report={"key":"abc","frame":0,"sky_rays":400,"unresolved_rays":176,"invalid_rays":0}
            cfg={"key":"abc","width":32,"height":18}
            self.assertIsNone(run.checked_frame(base,0,cfg))
            run.publish_frame(base,0,image,report)
            self.assertIsNotNone(run.checked_frame(base,0,cfg))
            self.assertIsNone(run.checked_frame(base,0,{**cfg,"key":"xyz"}))
            with (base/"frame_0000.png").open("ab") as f:
                f.write(b"corruption")
            self.assertIsNone(run.checked_frame(base,0,cfg))

    def test_composite_retains_foreground_and_rejects_invalid_light(self):
        v=np.ones((1,2,18))
        s=np.array([[0,1]])
        sky=np.zeros((1,2,3))
        sky[0,1]=2
        rgb=run.compose(v,s,sky,lambda x:x)
        np.testing.assert_array_equal(rgb, [[[1,1,1],[3,3,3]]])
        with self.assertRaises(ValueError):
            run.compose(v,np.array([[5,1]]),sky,lambda x:x)
        sky[0,0]=2
        with self.assertRaises(ValueError):
            run.compose(v,s,sky,lambda x:x)
