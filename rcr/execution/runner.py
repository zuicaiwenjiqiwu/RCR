"""Launch a single isolated task. No scientific packages in the controller."""
import json
import os
import platform
import re
import secrets
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from rcr.config import resolve
from rcr.execution import ROOT, output_lock
from rcr.io import digest, save, fingerprint


def now():
    return datetime.now(timezone.utc).isoformat()


def command(item, spec, params, exe, dest):
    if item["runtime"] == "python":
        argv = [exe, "-m", spec["module"]]
    elif item["runtime"] == "node":
        argv = [exe, str(ROOT / spec["script"])]
    else:
        argv = [exe]
    argv += [spec.get("output_flag", "--output"), str(dest)]
    for key, value in params.items():
        flag = spec.get("flags", {}).get(key, key.split(".")[-1].replace("_", "-"))
        if flag is None or value is None:
            continue
        if isinstance(value, bool):
            if value or key in spec.get("negatable", []):
                argv.append("--" + ("" if value else "no-") + flag)
        else:
            argv.extend(["--"+flag, str(value)])
    return argv


def metadata(item, spec, cfg, params, exe):
    files = [ROOT / "rcr", ROOT / (item["kind"]+"s") / item["id"]]
    files.extend(ROOT / p for p in spec.get("sources", []))
    files.extend(Path(params[k]) for k in spec.get("paths", []) if params[k])
    hashes = {}
    for path in files:
        for p in path.rglob("*") if path.is_dir() else [path]:
            if not p.is_file():
                if p == path:
                    raise FileNotFoundError(path)
                continue
            if p.suffix.lower() in {".pyc", ".md"} or "__pycache__" in p.parts:
                continue
            hashes[str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p)] = digest(p)
    version = [exe, "--version"]
    if item["runtime"] == "python":
        version = [exe, "-c", "import sys,importlib.metadata as m; print(sys.version); "
                   "print(sorted((d.name,d.version) for d in m.distributions() if d.name))"]
    env = {k: os.getenv(k) for k in spec.get("environment", [])}
    for key, value in env.items():
        if value and key in spec.get("environment_files", []) and Path(value).is_file():
            hashes[str(Path(value).resolve())] = digest(Path(value))
    for flag in spec.get("programs", []):
        value = params.get(flag)
        program = shutil.which(value) if value else None
        if program:
            hashes[str(Path(program).resolve())] = digest(Path(program))
    return dict(config_sha256=fingerprint(cfg), files=hashes, executable=exe,
                version=subprocess.check_output(version, text=True, cwd=ROOT).strip(),
                system=platform.platform(), environment=env)


def required_outputs(spec, params):
    yield from spec["outputs"]
    for rule in spec.get("conditional_outputs", []):
        if all(params[k] == v for k, v in rule["when"].items()):
            yield from rule["files"]


def git(*args):
    if not shutil.which("git"):
        return None
    p = subprocess.run(["git", *args], cwd=ROOT, capture_output=True)
    return p.stdout.decode(errors="replace").strip() if p.returncode == 0 else None


def run(item, args):
    spec = item["tasks"][args.task]
    cfg, params = resolve(item, args.task, args.config, args.set)
    name = re.sub(r"[^A-Za-z0-9_-]", "-", cfg["name"])[:50]
    base = ROOT/"output"/(item["kind"]+"s")/item["id"]
    rid = datetime.now().strftime("%Y%m%d-%H%M%S_")+name+"_"+secrets.token_hex(4)
    folder = args.resume.resolve(strict=True) if args.resume else base/rid
    if base.resolve() != base or folder.parent != base:
        raise ValueError("Resume requires a run directory of the selected component")
    runtime = item["runtime"]
    default = sys.executable if runtime == "python" else item.get("executable", runtime)
    exe = shutil.which(args.executable or os.getenv("RCR_"+item["id"].upper()+"_EXECUTABLE") or default)
    if not exe:
        raise ValueError(f"Missing {runtime} executable")
    exe = os.path.abspath(exe)
    dest = folder/"results"
    argv = command(item, spec, params, exe, dest)
    inputs = metadata(item, spec, cfg, params, exe)
    if args.resume:
        old = json.loads((folder/"inputs.json").read_text(encoding="utf8"))
        if old != inputs:
            changes = sorted(k for k in inputs if old.get(k) != inputs[k])
            changes += sorted(k for k in old["files"].keys() | inputs["files"].keys()
                              if old["files"].get(k) != inputs["files"].get(k))
            raise ValueError("Incompatible inputs: "+", ".join(changes))
    if args.dry_run:
        print(json.dumps(dict(config=cfg, command=argv), indent=2, ensure_ascii=False))
        return 0
    if not args.resume:
        folder.mkdir(parents=True, exist_ok=False)
    with output_lock(folder):
        print(folder, flush=True)
        record = folder/"run.json"
        if args.resume:
            old_run = json.loads(record.read_text(encoding="utf8"))
            if old_run["input_sha256"] != fingerprint(inputs) or old_run["command"] != argv:
                raise ValueError("Invalid run fingerprint")
            if old_run["status"] == "succeeded":
                if old_run["outputs"] and all((dest/f).is_file() and digest(dest/f) == h for f,h in old_run["outputs"].items()):
                    print("Verified completed run")
                    return 0
                raise ValueError("Completed results changed; start a fresh run")
            if not spec.get("resume", False) and dest.exists() and any(dest.iterdir()):
                raise ValueError("Partial outputs exist; this task requires a fresh run")
        (folder/"logs").mkdir(exist_ok=True)
        (folder/"checkpoints").mkdir(exist_ok=True)
        dest.mkdir(exist_ok=True)
        if args.resume:
            save(folder/"logs"/("run-"+secrets.token_hex(5)+".json"), old_run)
        save(folder/"config.json", cfg)
        save(folder/"inputs.json", inputs)
        state = dict(id=folder.name, component=item["id"], task=args.task, command=argv,
                     input_sha256=fingerprint(inputs), status="pending", started=now(),
                     backend=params.get("execution.backend", "cpu"), system=platform.platform(),
                     executable=exe, version=inputs["version"].splitlines()[0],
                     git=git("rev-parse","HEAD"), dirty=bool(git("status","--porcelain")),
                     exit_code=None, outputs={})
        save(record, state)
        start = time.monotonic()
        try:
            state["status"] = "running"
            save(record, state)
            with (folder/"logs/stdout.log").open("ab") as out, (folder/"logs/stderr.log").open("ab") as err:
                rc = subprocess.run(argv, cwd=ROOT, stdout=out, stderr=err).returncode
            state["exit_code"] = rc
            if rc:
                raise RuntimeError(f"Process exited {rc}: "+(folder/"logs/stderr.log").read_bytes()[-1200:].decode(errors="replace"))
            for pattern in required_outputs(spec, params):
                if not any(f.is_file() and f.stat().st_size for f in dest.glob(pattern)):
                    raise ValueError(f"Missing result: {pattern}")
            state["outputs"] = {f.relative_to(dest).as_posix(): digest(f)
                                for f in dest.rglob("*") if f.is_file() and f.name != ".lock"}
            state["status"] = "succeeded"
        except BaseException as exc:
            state.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=str(exc))
            raise
        finally:
            state.update(ended=now(), elapsed_s=time.monotonic()-start)
            save(record, state)
    return 0
