if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import tempfile, unittest
from pipelines.hybrid.hybrid import over,display,cached,digest,write,Path,np

class HybridTest(unittest.TestCase):
    def test_premultiplied(self):
        bg=np.full((1,3,3),4.0)
        fg=np.array([[[0,0,0,0],[.5,1,2,.5],[3,2,1,1]]])
        np.testing.assert_allclose(over(bg,fg),[[[4,4,4],[2.5,3,4],[3,2,1]]])
        with self.assertRaises(ValueError): over(bg,fg[:,:,:3])

    def test_tone(self):
        rgb=np.array([[[0,1,1e5]]],dtype=np.float32)
        self.assertEqual(display(rgb,1,0).tolist(),[[[0,188,255]]])
        self.assertGreater(display(rgb,2,0)[0,0,1],188)

    def test_cache_detects_stale_and_partial(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            d=Path(tmp)/"0000"
            d.mkdir()
            job=dict(folder=str(d),key="a")
            image=d/"test"
            image.write_bytes(b"ok")
            write(d/"done.json",dict(key="a",files=["0000/test"],sha256=digest([image])))
            self.assertTrue(cached(job))
            self.assertFalse(cached(dict(job,key="b")))
            image.write_bytes(b"corrupt")
            self.assertFalse(cached(job))
            image.unlink()
            self.assertFalse(cached(job))

if __name__=="__main__":
    unittest.main()
