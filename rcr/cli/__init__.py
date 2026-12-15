"""RCR CLI. Discovery and dispatch depend only on the standard library."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from rcr.registry import discover
from rcr.execution import ROOT
from rcr.execution.runner import run


def test(target, items):
    if target != "all" and target not in items:
        raise ValueError(f"Unknown test target {target}")
    commands = []
    if target in ("all", "kerr"):
        commands.append(["node", "--test", *map(str, sorted((ROOT/"tests/engines/kerr").glob("*.test.js")))])
    if target != "kerr":
        spec = items.get(target, {})
        folder = spec.get("tests", "tests" if target == "all" else f"tests/engines/{target}")
        if "test_command" not in spec and not list((ROOT/folder).rglob("test*.py")):
            raise ValueError(f"No tests under {folder}")
        if "test_command" in spec:
            commands.append(spec["test_command"])
        else:
            commands.append([sys.executable, "-m", "unittest", "discover", "-s", folder, "-t", ".", "-p", spec.get("test_pattern", "test*.py"), "-v"])
    (ROOT/"output").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT/"output") as tmp:
        env = dict(os.environ, TEMP=tmp, TMP=tmp, TMPDIR=tmp, OPENCV_IO_ENABLE_OPENEXR="1")
        results = [subprocess.run(cmd, cwd=ROOT, env=env).returncode for cmd in commands]
    return int(any(results))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m rcr")
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("list")
    for action in ("info", "test", "run", "produce"):
        p = sub.add_parser(action)
        p.add_argument("id")
        if action in ("run", "produce"):
            if action == "run":
                p.add_argument("task")
            else:
                p.set_defaults(task="produce")
            p.add_argument("--config", type=Path, required=True)
            p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
            p.add_argument("--executable")
            p.add_argument("--dry-run", action="store_true")
            p.add_argument("--resume", type=Path)
    a = parser.parse_args(argv)
    try:
        items = discover()
        if a.action == "list":
            for name, item in items.items():
                print(f"{item['kind']:12} {name:24} {item['name']} ({', '.join(item['tasks'])})")
            return 0
        if a.action == "test":
            return test(a.id, items)
        item = items[a.id]
        if a.action == "info":
            print(json.dumps(item, ensure_ascii=False, indent=2))
            return 0
        if (a.action == "run") != (item["kind"] == "engine"):
            raise ValueError("Use run for engines and produce for productions")
        return run(item, a)
    except (KeyError, OSError, ValueError, TypeError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))
