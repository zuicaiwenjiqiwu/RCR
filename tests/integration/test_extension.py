"""A fourth, non-imaging engine installed only in a disposable checkout."""
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from rcr.execution import ROOT


class ExtensionTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        shutil.copytree(ROOT/"rcr", self.root/"rcr")
        (self.root/"engines").mkdir()
        (self.root/"engines/__init__.py").touch()
        shutil.copytree(ROOT/"templates/engine", self.root/"engines/oscillator")
        self.base = ["run","oscillator","simulate","--config","engines/oscillator/examples/period.json"]

    def call(self, *args, ok=True):
        result = subprocess.run([sys.executable, "-m", "rcr", *args], cwd=self.root,
                                text=True, capture_output=True, timeout=30,
                                env=dict(os.environ, PYTHONPATH=""))
        self.assertEqual(result.returncode == 0, ok, result.stderr)
        return result.stdout.strip()

    def test_period_and_resume(self):
        self.assertIn("oscillator", self.call("list"))
        self.call(*self.base,"--dry-run")
        self.assertFalse((self.root/"output").exists())
        folder = Path(self.call(*self.base))
        with (folder/"results/states.csv").open() as fp:
            rows = list(csv.DictReader(fp))
        self.assertEqual(len(rows), 101)
        for row in rows:
            self.assertAlmostEqual(float(row["energy"]), 2.)
        self.assertAlmostEqual(float(rows[25]["v"]), -2.)
        self.assertAlmostEqual(float(rows[-1]["x"]), 1.)
        self.assertIn("Verified", self.call(*self.base,"--resume",folder))
        self.call(*self.base,"--resume",folder,"--set","steps=5",ok=False)
        (folder/"results/states.csv").write_text("truncated")
        self.call(*self.base,"--resume",folder,ok=False)

    def test_override_failure_and_isolation(self):
        self.call(*self.base,"--set","typo=3",ok=False)
        failed = Path(self.call(*self.base,"--set","steps=0",ok=False))
        run = json.loads((failed/"run.json").read_text())
        self.assertEqual(run["status"], "failed")
        self.assertNotEqual(run["exit_code"], 0)
        folder = Path(self.call(*self.base,"--set","steps=4"))
        self.assertNotEqual(folder, failed)
        self.assertEqual(len((folder/"results/states.csv").read_text().splitlines()),6)
