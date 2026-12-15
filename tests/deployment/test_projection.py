import unittest
from pathlib import Path
import tempfile
import numpy as np
from engines.kerr_infall.backends import (perspective, cubemap, equirectangular, sample_pano,
                                write_exr, read_exr, tiles)


class Projections(unittest.TestCase):
    def test_axes(self):
        for name, field in cubemap(3).items():
            expect = np.eye(3)["xyz".index(name[1])] * (1 if name[0]=='p' else -1)
            np.testing.assert_allclose(field[1, 1], expect, atol=2e-15)
        full = perspective(33, 24, 100, 50, 14)
        chunks = [perspective(33, 24, 100, 50, 14, rows=t) for t in tiles(33, 24, 7)]
        np.testing.assert_array_equal(full, np.concatenate(chunks))

    def test_poles_seam_and_pixel_centres(self):
        pano = equirectangular(64, 32)
        np.testing.assert_allclose(sample_pano(pano, pano), pano, atol=1e-14)
        a, b = sample_pano(pano, [[1e-9,0,-1], [-1e-9,0,-1]])
        np.testing.assert_allclose(a, b, atol=3e-9)
        self.assertGreater(sample_pano(pano, [0,1,0])[1], .99)
        for d in cubemap(17).values():
            np.testing.assert_allclose(sample_pano(pano, d), d, atol=.05)

    def test_exr(self):
        im = np.array([[[.9,5.,-1.],[.25,0.,500.]]], np.float32)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/"linear.exr"
            write_exr(path, im)
            np.testing.assert_array_equal(read_exr(path), im)
            with self.assertRaises(ValueError):
                write_exr(path, im*np.nan)
