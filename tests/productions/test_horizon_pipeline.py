"""Exercise public commands at tiny resolution. No GPU or Blender is required."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import shutil

import numpy as np

from productions.beyond_the_horizon.rendering.fields import digest, save_png
from productions.beyond_the_horizon.render import main, parse, select
from productions.beyond_the_horizon.timeline import ROOT, read_config
from productions.beyond_the_horizon.composition.video import validate


class Integration(unittest.TestCase):
    def test_modes(self):
        cfg = read_config()
        self.assertEqual(select(parse(["--mode", "single", "--profile", "test"]),cfg), [624])
        self.assertEqual(len(select(parse(["--mode","proof"]), cfg)), 15)
        self.assertEqual(list(select(parse(["--mode", "full", "--start","10","--end","13"]),cfg)), [10,11,12])
        for a in (["--mode","full","--end","541"], ["--mode","single","--frame","-1"]):
            with self.assertRaises(ValueError):
                select(parse(a),cfg)

    def test_revalidate_cpu_and_hud_ray(self):
        (ROOT/"output").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT/"output") as folder:
            out = Path(folder)
            cfg = read_config()
            cfg["profiles"]["smoke"].update(width=32,height=18,pano_width=16)
            config = out/"tiny.json"
            config.write_text(json.dumps(cfg),encoding="utf8")
            args = ["--config",str(config),"--mode","single","--stage","physics",
                    "--profile","smoke","--output",str(out)]
            with contextlib.redirect_stdout(io.StringIO()):
                main(args)
                plate = out/"perspective/0312.exr"
                original = digest(plate)
                state = json.loads((out/"states/0312.json").read_text(encoding="utf8"))
                self.assertEqual(state["horizon_status"],"inside")
                self.assertGreater(state["frequency_shift"],0.)
                stat = json.loads((out/"diagnostics/perspective/0312.json").read_text())
                self.assertEqual(sum(stat["counts"]),32*18)
                self.assertEqual(stat["counts"][-2:],[0,0])
                plate.write_bytes(b"partial")
                main(args)
                self.assertEqual(digest(plate),original)
                with self.assertRaisesRegex(ValueError,"Incompatible"):
                    main([*args,"--profile","draft"])

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"),"FFmpeg unavailable")
    def test_decode_rejects_wrong_length(self):
        import subprocess
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            for i in range(3):
                save_png(path/f"{i:04}.png",np.full((18,32,3), i*30, dtype=np.uint8))
            movie = path/"test.mp4"
            subprocess.run(["ffmpeg","-v","error","-framerate","12","-i",str(path/"%04d.png"),
                            "-c:v","libx264","-pix_fmt","yuv420p",str(movie)],check=True)
            validate(movie,12,3,32,18,False,"ffmpeg","ffprobe")
            with self.assertRaises(ValueError):
                validate(movie,12,4,32,18,False,"ffmpeg","ffprobe")


class Reporting(unittest.TestCase):
    def test_nearest_rank_distribution(self):
        from productions.beyond_the_horizon.validation.report import distribution
        self.assertEqual(distribution(range(1, 101)), [5050, 50.5, 50, 95, 99, 100])

    def test_refuse_inconsistent_manifest(self):
        from productions.beyond_the_horizon.validation.report import summarize
        (ROOT/"output").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT/"output") as folder:
            out = Path(folder)
            for name, record in [
                ("production_config", {"key":"new", "scene":{}}),
                ("composite_config", {"key":"grade"}),
                ("validation", {"physics_key":"old", "film_key":"grade"})]:
                (out/(name+".json")).write_text(json.dumps(record), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "changed"):
                summarize(out)
