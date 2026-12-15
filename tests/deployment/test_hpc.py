import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(sys.platform.startswith("linux"), "Slurm runs Linux")
class HPC(unittest.TestCase):
    def test_submit(self):
        env = {k:v for k,v in os.environ.items() if not k.startswith("RCR_")}
        env["RCR_DRY_RUN"] = "1"
        def launch(*argv, **extra):
            return subprocess.run(["bash","deploy/slurm/beyond_the_horizon/submit.sh",*argv], cwd=ROOT,
                                  capture_output=True, text=True, env={**env, **extra})
        good = launch("range","0","1080")
        self.assertEqual(good.returncode, 0, good.stderr)
        self.assertIn("--time=120", good.stdout)
        self.assertEqual(launch("single","72",RCR_CABIN="panoramic").returncode, 0)
        self.assertEqual(launch("single","72",RCR_CABIN="spherical").returncode, 0)
        camera="productions/beyond_the_horizon/configs/natural_gaze.json"
        self.assertEqual(launch("proof",RCR_CABIN="spherical",RCR_CONFIG=camera).returncode, 0)
        for args, kw in [(("single","72"),dict(RCR_CABIN="other")),
                         (("proof",),dict(RCR_CONFIG="not-there.json")),
                         (("proof",),dict(RCR_CONFIG="README.md")),
                         (("range","0","541"),dict(RCR_PROFILE="preview")),
                         (("single","1080"),{}), (("range","99","99"),{}),
                         (("proof",),dict(RCR_TIME="02:00:01")),
                         (("full",),dict(RCR_OUTPUT="output/../foo")),
                         (("parity",),dict(RCR_BACKEND="opencl",RCR_GRES=""))]:
            self.assertEqual(launch(*args, **kw).returncode, 2)

    def test_camera_config_reaches_worker_arguments(self):
        path="productions/beyond_the_horizon/configs/natural_gaze.json"
        env = {k:v for k,v in os.environ.items() if not k.startswith("RCR_")}
        env.update(RCR_CONFIG=path, RCR_CABIN="spherical")
        proc=subprocess.run(["bash","-c",
            'set -euo pipefail; source deploy/slurm/common/common.sh; source deploy/slurm/beyond_the_horizon/args.sh; '
            'phase02_args single 624; printf "%s\n" "${args[@]}"'],
            cwd=ROOT,env=env,capture_output=True,text=True)
        self.assertEqual(proc.returncode,0,proc.stderr)
        args=proc.stdout.splitlines()
        self.assertEqual(args[args.index("--config")+1], str(ROOT/path))
        self.assertEqual(args[args.index("--cabin")+1], "spherical")
        self.assertEqual(args[args.index("--frame")+1], "624")

    def test_monitor(self):
        from deploy.slurm.beyond_the_horizon.monitor import summarize
        rows = [dict(total_s=i, ray_s=.5, failed_rays=int(i==10)) for i in range(1,21)]
        stats = summarize(rows)
        self.assertEqual(stats["stages"]["total_s"]["p95"], 19)
        self.assertIsNone(stats["stages"]["blender_s"])
        self.assertEqual(stats["frames_with_failed_rays"], 1)

    def test_mocked_child(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d/"productions/beyond_the_horizon").mkdir(parents=True)
            (d/"productions/__init__.py").touch()
            (d/"productions/beyond_the_horizon"/"__init__.py").touch()
            (d/"productions/beyond_the_horizon"/"render.py").write_text(
                'from pathlib import Path\nimport sys\n'
                'assert sys.argv[1:]==["--frame","15"]\n'
                'Path("metrics").mkdir(exist_ok=True)\n'
                'Path("metrics/0015.json").write_text(\'{"frame":15,"total_s":0.1}\')\n')
            p = subprocess.run([sys.executable, str(ROOT/"deploy/slurm/beyond_the_horizon/monitor.py"),
                                "--output", td, "--module","productions.beyond_the_horizon.render","--","--frame","15"], cwd=d)
            self.assertEqual(p.returncode, 0)
            record = json.loads(next((d/"jobs").glob("*.json")).read_text())
            self.assertEqual(record["frames_measured"], 1)
            self.assertEqual(record["exit_code"], 0)
