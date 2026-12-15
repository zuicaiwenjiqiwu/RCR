import ast
import json
import re
import unittest
from rcr.execution import ROOT
from rcr.config import resolve
from rcr.registry import discover


class Structure(unittest.TestCase):
    def test_boundaries(self):
        for layer in ("engines","pipelines","rcr"):
            for path in (ROOT/layer).rglob("*.py"):
                for node in ast.walk(ast.parse(path.read_text(encoding="utf8"))):
                    if not isinstance(node, (ast.Import, ast.ImportFrom)):
                        continue
                    names = [node.module or ""] if isinstance(node, ast.ImportFrom) else [n.name for n in node.names]
                    for name in names:
                        self.assertNotEqual(name.split(".")[0],"productions",path)
                        if name.startswith("engines."):
                            self.assertNotEqual(layer,"rcr",path)
                            if layer == "engines":
                                self.assertEqual(name.split(".")[1], path.relative_to(ROOT).parts[1],path)
        for path in (ROOT/"engines").rglob("*.js"):
            self.assertNotIn("productions/",path.read_text(encoding="utf8"),path)

    def test_examples(self):
        items = discover()
        for root in ("experiments","productions"):
            for path in (ROOT/root).rglob("*.json"):
                config = json.loads(path.read_text(encoding="utf8"))
                if isinstance(config,dict) and config.get("schema") == "rcr.task/1":
                    item = items[config.get("engine") or config["production"]]
                    resolve(item, config["task"], path, [])

    def test_document_links(self):
        paths = list(ROOT.glob("*.md"))
        for root in ("engines","templates","deploy","docs","productions","experiments","assets"):
            paths.extend((ROOT/root).rglob("*.md"))
        for path in paths:
            if {"deploy-spherical-8f73355","project-progress"}.intersection(path.parts):
                continue  # external snapshots, outside the versioned distribution
            for link in re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf8")):
                ref = link.split("#")[0]
                if ref and "://" not in ref and not ref.startswith("mailto:"):
                    self.assertTrue((path.parent/ref).exists(), (path,ref))
