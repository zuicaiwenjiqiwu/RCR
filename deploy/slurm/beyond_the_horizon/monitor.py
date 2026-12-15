"""Linux job wrapper: one record per attempt plus independent per-frame timing summary."""
import argparse
import json
import math
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time


def summarize(rows):
    def numbers(key):
        vals = sorted(float(r[key]) for r in rows if r.get(key) is not None)
        if not vals:
            return None
        return dict(n=len(vals), mean=sum(vals)/len(vals), total=sum(vals), peak=vals[-1],
                    **{f"p{p}":vals[math.ceil(p*len(vals)/100)-1] for p in [50,90,95,99]})
    return dict(frames_measured=len(rows), stages={k:numbers(k) for k in
                ("total_s","ray_s","panorama_s","blender_s","composite_s")},
                failed_rays=sum(r.get("failed_rays", 0) for r in rows),
                frames_with_failed_rays=sum(bool(r.get("failed_rays")) for r in rows),
                frame_retries=sum(r.get("retries",0) for r in rows))


def process_memory(pid):
    """Sample this child's process group only; never equate whole-card memory to MIG usage."""
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,used_gpu_memory",
                                      "--format=csv,noheader,nounits"], timeout=2, text=True,
                                      stderr=subprocess.DEVNULL)
        values = []
        for line in out.splitlines():
            p, size = line.split(",", 1)
            try:
                if os.getpgid(int(p)) == pid:
                    values.append(int(size))
            except (ProcessLookupError, PermissionError):
                continue
        return sum(values) if values else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def snapshot(out):
    return {f:f.stat().st_mtime_ns for f in (out/"metrics").glob("[0-9]*.json")}


def run(out, module, cli):
    out.mkdir(parents=True, exist_ok=True)
    reports = out / "jobs"
    reports.mkdir(exist_ok=True)
    prev = snapshot(out)
    setup = out / "composite_config.json"
    stamp_before = setup.stat().st_mtime_ns if setup.exists() else None
    start = time.monotonic()
    job = os.getenv("SLURM_JOB_ID", "local")
    attempt = int(os.getenv("RCR_ATTEMPT", 0))
    label = f"{job}-{attempt}-{time.time_ns()}"
    child = subprocess.Popen([sys.executable, "-u", "-m", module, *cli], start_new_session=True)
    stopped = False
    def finish(signum, frame):
        nonlocal stopped
        stopped = True
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    signal.signal(signal.SIGTERM, finish)
    signal.signal(signal.SIGINT, finish)
    gpu_samples = []
    while child.poll() is None:
        if stopped:
            try:
                child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child.wait()
            break
        sample = process_memory(child.pid)
        if sample is not None:
            gpu_samples.append(sample)
        try:
            child.wait(timeout=1)
        except subprocess.TimeoutExpired:
            pass
    elapsed = time.monotonic()-start
    cpu = resource.getrusage(resource.RUSAGE_CHILDREN)
    rows = [json.loads(f.read_text(encoding="utf-8")) for f, stamp in snapshot(out).items()
            if prev.get(f) != stamp]
    report = summarize(rows)
    if setup.exists() and setup.stat().st_mtime_ns != stamp_before:
        report["cabin_preparation_s"] = json.loads(setup.read_text(encoding="utf-8")).get("preparation_elapsed_s")
    report["reused_physics_records"] = sum(bool(row.get("reused_physics")) for row in rows)
    report["arguments"] = cli
    storage = {}
    for path in out.rglob("*"):
        if path.is_file() and not path.is_symlink():
            head = path.relative_to(out).parts[0]
            storage[head] = storage.get(head, 0) + path.stat().st_size
    alloc = os.getenv("RCR_ALLOC_GPU")
    report.update(job_id=job, attempt_zero_based=attempt, wall_s=elapsed,
                  exit_code=child.returncode, module=module, cpu_s=cpu.ru_utime+cpu.ru_stime,
                  cpu_count=int(os.getenv("SLURM_CPUS_PER_TASK", "0")) or None,
                  max_child_rss_kib=cpu.ru_maxrss, storage_bytes=storage,
                  process_gpu_sample_peak_mib=max(gpu_samples, default=None),
                  gpu_samples=len(gpu_samples),
                  allocated_instance_hours=(elapsed*int(alloc)/3600 if alloc else None))
    dst = reports / (label + ".json")
    dst.write_text(json.dumps(report, allow_nan=False, indent=2)+"\n", encoding="utf-8")
    print(f"Resource record: {dst}, exit={child.returncode}, {elapsed:.2f}s")
    return 124 if stopped else (128-child.returncode if child.returncode < 0 else child.returncode)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--module", choices=["productions.beyond_the_horizon.render", "engines.kerr_infall.backends.parity", "engines.kerr_infall.backends.lightfield"], required=True)
    p.add_argument("cli", nargs=argparse.REMAINDER)
    args = p.parse_args()
    raise SystemExit(run(args.output, args.module, args.cli[1:] if args.cli[:1]==["--"] else args.cli))
