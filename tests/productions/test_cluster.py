"""Run from the project root. Encoding smoke test uses generated test frames only."""
if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from productions.flyby import cluster as c


class TestCluster(unittest.TestCase):
    def test_timeline(self):
        missing = set(range(480)) - set(c.PROOF)
        spans = list(c.spans(missing, 12))
        self.assertEqual([i for a, b in spans for i in range(a, b + 1)], sorted(missing))
        for a, b in spans:
            self.assertLess(b-a, 12)
            self.assertFalse(any(a < cut <= b for cut in (42, 210, 450)))

    def test_lighting(self):
        self.assertEqual(c.keys_for(120, 120, 12), [120])
        self.assertEqual(c.keys_for(121, 121, 12), [120, 132])
        self.assertEqual(c.keys_for(228, 239, 12), [228, 239])
        for i in range(240):
            keys = c.keys_for(i, i, 12)
            self.assertLessEqual(keys[0], i)
            self.assertGreaterEqual(keys[-1], i)
            self.assertTrue(all(0 <= k <= 239 for k in keys))

    @unittest.skipUnless(all(c.shutil.which(c.os.getenv("RCR_"+s.upper(),s))
                             for s in ("ffmpeg","ffprobe")), "FFmpeg tools required")
    def test_checkpoint_and_encode(self):
        Path('output').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir='output') as folder:
            p = c.Pipeline.__new__(c.Pipeline)
            p.logs = p.d = Path(folder).resolve()
            p.args = SimpleNamespace(threads=2)
            p.ffmpeg = c.executable("RCR_FFMPEG", "ffmpeg")
            p.ffprobe = c.executable("RCR_FFPROBE", "ffprobe")
            p.env = dict(c.os.environ)
            p.record = p.d / 'hashes.json'
            p.hashes = {}
            p.cut = p.d / 'cut'
            p.cut.mkdir()
            pic = c.np.zeros((540, 960, 3), c.np.uint8)
            for i in range(480):
                name = p.cut / f'{i:04}.png'
                pic[:, i*2:i*2+2] = (180, 100, 40)
                self.assertTrue(c.cv2.imwrite(str(name), pic))
            p.mark(name)
            self.assertTrue(p.valid(name))
            p.encode()
            self.assertTrue(p.valid(p.d / 'flyby_960.mp4'))
            name.write_bytes(b'partial')
            self.assertFalse(p.valid(name))
            self.assertTrue((p.d / 'validation.json').is_file())

    def test_ray_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            p = c.Pipeline.__new__(c.Pipeline)
            p.d = Path(folder)
            p.cfg = {"rays": {"LIGHT_STRIDE": 12}}
            p.record = p.d / "verified.json"
            p.hashes = {}
            meta, bg, env = p.ray_paths("cabin", 239)
            meta.parent.mkdir(parents=True)
            c.save(meta, {"i": 239, "width": c.WIDTH, "height": c.HEIGHT, "stats": {"error": 0},
                          "envWidth": 320, "envStats": {"error": 0}})
            c.np.ones(c.WIDTH * c.HEIGHT * 3, c.np.float32).tofile(bg)
            c.np.ones(320 * 160 * 3, c.np.float32).tofile(env)
            p.verify_ray("cabin", 239)
            self.assertTrue(all(p.valid(f) for f in (meta, bg, env)))
            env.write_bytes(b'truncated')
            self.assertFalse(p.valid(env))
            with self.assertRaisesRegex(ValueError, "Invalid ray layer"):
                p.verify_ray("cabin", 239)


if __name__ == '__main__':
    unittest.main()
