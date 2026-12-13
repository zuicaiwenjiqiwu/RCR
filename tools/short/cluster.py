"""Checkpointed CPU ray tracing and headless Cycles for the 20 s flyby."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import cv2
import numpy as np
import PIL
from PIL import ImageFont

ROOT = Path(__file__).resolve().parents[2]
S = Path("tools/short")
SCORE = Path("assets/audio/Decoherence_Flyby_20s.wav")
CABIN_ASSET = Path("assets/observation_window.blend")
SHIP_ASSET = Path("assets/flyby_ship.blend")
PROOF = [20, 150, 330, 465]
WIDTH, HEIGHT, FPS, FRAMES = 960, 540, 24, 480
CUTS = (0, 42, 210, 450, FRAMES)


class SetupError(ValueError):
    pass


def executable(env, fallback):
    cmd = shutil.which(os.getenv(env, fallback))
    if not cmd:
        raise SetupError(f"Set {env} to a working {fallback} executable")
    return str(Path(cmd).resolve())


@contextmanager
def output_lock(folder):
    if ROOT / "output" not in folder.parents:
        raise SetupError("Choose a subdirectory under output/")
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("a+b") as fd:
        try:
            if os.name == "nt":
                import msvcrt
                fd.seek(0)
                msvcrt.locking(fd.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (BlockingIOError, PermissionError, OSError) as err:
            print(f"Another process has the render directory open: {folder}: {err}", file=sys.stderr)
            raise SystemExit(75) from err
        yield


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf8")
    tmp.replace(path)


def spans(indices, batch, cuts=CUTS):
    """Keep batches inside a single shot and skip previously verified frames."""
    for start, stop in zip(cuts, cuts[1:]):
        i = start
        while i < stop:
            if i not in indices:
                i += 1
                continue
            first = i
            while i < stop and i in indices and i - first < batch:
                i += 1
            yield first, i - 1


def keys_for(first, last, stride):
    # Shot-local frame 239 is always the final lighting key.
    return sorted({min(i, 239) for i in range(first // stride * stride,
                   ((last + stride - 1) // stride + 1) * stride, stride)})


def version(*args):
    return subprocess.check_output(args, text=True, errors="replace").splitlines()[0]


def validate_video(movie, ffmpeg="ffmpeg", ffprobe="ffprobe"):
    raw = subprocess.check_output([
        ffprobe, "-v", "error", "-count_frames", "-show_entries",
        "stream=codec_type,width,height,avg_frame_rate,nb_read_frames,start_time,duration:"
        "format=duration:format_tags=comment", "-of", "json", movie])
    info = json.loads(raw)
    v, a = info["streams"]
    if (v["codec_type"], v["width"], v["height"], v["avg_frame_rate"], v["nb_read_frames"]) != (
            "video", WIDTH, HEIGHT, f"{FPS}/1", str(FRAMES)):
        raise ValueError(info)
    if (a["codec_type"] != "audio" or any(float(x["start_time"]) != 0 or
        abs(float(x["duration"]) - 20) > .001 for x in (v, a)) or
        float(info["format"]["duration"]) != 20 or "Scott Buckley" not in info["format"]["tags"]["comment"]):
        raise ValueError(info)
    subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-xerror", "-i", movie,
                    "-map", "0", "-f", "null", "-"], check=True)
    return info


class Pipeline:
    def __init__(self, args):
        self.args = args
        self.d = args.output.resolve()
        self.logs = self.d / "logs"
        self.cut = self.d / "cut"
        self.cfg = json.loads(Path("hpc/test960.json").read_text(encoding="utf-8"))
        if self.cfg["rays"]["WIDTH"] != WIDTH or not 1 <= self.cfg["rays"]["LIGHT_STRIDE"] <= 12 or min(
                self.cfg[k] for k in ("batch", "light_samples", "ship_samples")) < 1:
            raise SetupError("Invalid 960p test configuration")
        self.blender = executable("RCR_BLENDER", "blender")
        self.node = executable("RCR_NODE", "node")
        self.ffmpeg = executable("RCR_FFMPEG", "ffmpeg")
        self.ffprobe = executable("RCR_FFPROBE", "ffprobe")
        self.fonts = []
        for key in ("SERIF", "SANS"):
            font = os.getenv("RCR_FONT_" + key)
            if not font:
                raise SetupError(f"Set RCR_FONT_{key} to a CJK font path (see hpc/ENVIRONMENT.md)")
            self.fonts.append(Path(font).resolve())
        self.index = int(os.getenv("RCR_FONT_INDEX", "0"))
        for f in self.fonts:
            ImageFont.truetype(str(f), 24, index=self.index)
        for f in CABIN_ASSET, SHIP_ASSET, SCORE:
            if not f.is_file() or f.stat().st_size < 1024:
                raise SetupError(f"Missing media asset {f}. Run git lfs pull")
        files = [*sorted(Path("src").rglob("*.js")), Path("tools/cycles.py"),
                 Path("examples/inclined.json"), Path("examples/observation_window.json"),
                 CABIN_ASSET, SHIP_ASSET, SCORE]
        files += [S / x for x in ("cluster.py", "plan.mjs", "render_layers.mjs", "flyby_ship.py",
                                   "cabin_foreground.py", "compose_film.py", "cycles_device.py")]
        device = os.getenv("RCR_DEVICE", "CPU").strip().upper()
        if device not in ("CPU", "CUDA", "OPTIX"):
            raise SetupError("RCR_DEVICE must be CPU, CUDA or OPTIX")
        node = version(self.node, "-v")
        if tuple(map(int, node.lstrip("v").split(".")[:2])) < (22, 2):
            raise SetupError("Node >=22.2 required")
        settings = dict(config=self.cfg, device=device, node=node, blender=version(self.blender, "-v"),
                        python=sys.version.split()[0], libraries=[np.__version__, cv2.__version__, PIL.__version__],
                        ffmpeg=version(self.ffmpeg, "-version"), ffprobe=version(self.ffprobe, "-version"),
                        fonts=[digest(f) for f in self.fonts], index=self.index,
                        sha256={f.as_posix(): digest(f) for f in files})
        manifest = self.d / "manifest.json"
        if manifest.exists():
            if json.loads(manifest.read_text()) != settings:
                raise SetupError("Render inputs changed. Use a new RCR_OUTPUT directory.")
        elif any(p.name not in ("logs", "cut", ".lock", "manifest.tmp") for p in self.d.iterdir()) or (
                self.cut.exists() and any(self.cut.iterdir())):
            raise SetupError("Refusing to mix with existing unverified output")
        else:
            save(manifest, settings)
        self.signature = digest(manifest)
        self.logs.mkdir(exist_ok=True)
        self.cut.mkdir(exist_ok=True)
        cv2.setNumThreads(args.threads)
        self.env = dict(os.environ, RCR_DEVICE=device, RCR_SHORT_DIR=str(self.d),
                        RCR_RESUME="0", RCR_RAY_JOBS=str(args.jobs),
                        BLENDER_USER_RESOURCES=str(self.d / "blender-config"),
                        OPENCV_FOR_THREADS_NUM=str(args.threads))
        self.env.update({"RCR_" + k: str(v) for k, v in self.cfg["rays"].items()})
        self.record = self.d / "verified.json"
        self.hashes = json.loads(self.record.read_text()) if self.record.exists() else {}
        if self.hashes.setdefault("manifest", self.signature) != self.signature:
            raise SetupError("Checkpoint manifest mismatch")

    def run(self, name, *cmd, **env):
        print(time.strftime("%Y-%m-%d %H:%M:%S"), name, flush=True)
        with (self.logs / (name + ".log")).open("a", encoding="utf8") as log:
            print(time.ctime(), list(map(str, cmd)), env, file=log, flush=True)
            subprocess.run(list(map(str, cmd)), env={**self.env, **env},
                           stdout=log, stderr=subprocess.STDOUT, check=True)

    def valid(self, path):
        key = path.relative_to(self.d).as_posix()
        return key in self.hashes and path.is_file() and digest(path) == self.hashes[key]

    def mark(self, *paths):
        for path in paths:
            self.hashes[path.relative_to(self.d).as_posix()] = digest(path)
        save(self.record, self.hashes)

    def with_env(self, shot, i):
        return shot == "cabin" and (i % self.cfg["rays"]["LIGHT_STRIDE"] == 0 or i == 239)

    def ray_paths(self, shot, i):
        p = self.d / (shot + "-full") / f"{i:04}"
        paths = [p / "meta.json", p / "bg.rgb"]
        if self.with_env(shot, i):
            paths.append(p / "env.rgb")
        return paths

    def verify_ray(self, shot, i):
        meta, bg, *env = self.ray_paths(shot, i)
        m = json.loads(meta.read_text(encoding="utf-8"))
        if (m["i"], m["width"], m["height"]) != (i, WIDTH, HEIGHT) or m["stats"]["error"]:
            raise ValueError(f"Invalid ray metadata: {meta}")
        paths = [(bg, WIDTH * HEIGHT)]
        if env:
            if m["envWidth"] != 320 or m["envStats"]["error"]:
                raise ValueError(f"Invalid environment metadata: {meta}")
            paths.append((env[0], 320 * 160))
        for path, pixels in paths:
            rgb = np.fromfile(path, np.float32)
            if path.stat().st_size != pixels * 12 or not np.isfinite(rgb).all() or not rgb.any():
                raise ValueError(f"Invalid ray layer: {path}")
        self.mark(meta, bg, *env)

    def rays(self, shot, lo, hi):
        missing = {i for i in range(lo, hi + 1) if not all(self.valid(p) for p in self.ray_paths(shot, i))}
        for first, last in spans(missing, self.cfg["batch"], (lo, hi + 1)):
            frames = range(first, last + 1)
            for i in frames:
                self.ray_paths(shot, i)[0].unlink(missing_ok=True)
            try:
                self.run(f"{shot}-{first:04}-{last:04}", self.node, S / "render_layers.mjs", shot, "full",
                         RCR_FIRST=str(first), RCR_LAST=str(last))
            except subprocess.CalledProcessError:
                # A worker may fail after its peers finished. Meta is written last.
                for i in frames:
                    if self.ray_paths(shot, i)[0].is_file():
                        try:
                            self.verify_ray(shot, i)
                        except (ValueError, OSError, KeyError) as err:
                            print(err, file=sys.stderr)
                raise
            for i in frames:
                self.verify_ray(shot, i)

    def light(self, i):
        path = self.d / "cabin-light" / f"{i:04}" / "fg0.exr"
        if self.valid(path):
            return
        self.rays("cabin", i, i)
        path.unlink(missing_ok=True)
        label = f"light-{i:04}"
        self.run(label, sys.executable, S / "cabin_foreground.py", "--blender", self.blender,
            "--dir", self.d, "--width", WIDTH, "--key", i, "--threads", self.args.threads,
                 "--samples", self.cfg["light_samples"], "--force")
        shutil.copyfile(path.parents[1] / "cycles.log", self.logs / (label + "-cycles.log"))
        a = cv2.imread(str(path), -1)
        if a is None or a.shape != (HEIGHT, WIDTH, 4) or not np.isfinite(a).all() or not a[:, :, 3].any():
            raise ValueError(path)
        self.mark(path)

    def ship(self, lo, hi):
        root = self.d / "ship"
        paths = {i: root / "frames" / f"{i:04}.png" for i in range(lo, hi + 1)}
        missing = {i for i, path in paths.items() if not self.valid(path)}
        for first, last in spans(missing, self.cfg["batch"], (lo, hi + 1)):
            for i in range(first, last + 1):
                paths[i].unlink(missing_ok=True)
            self.run(f"ship-{first:04}-{last:04}", self.blender, "-b", "--factory-startup", "--disable-autoexec",
                     "-t", self.args.threads, "--python-exit-code", 1, "-P", S / "flyby_ship.py", "--",
                     root, "render", "--width", WIDTH, "--height", HEIGHT, "--first", first,
                     "--last", last, "--samples", self.cfg["ship_samples"], "--asset", SHIP_ASSET)
            for i in range(first, last + 1):
                path = paths[i]
                frame = cv2.imread(str(path), -1)
                if frame is None or frame.shape != (HEIGHT, WIDTH, 4) or not frame[:, :, 3].any():
                    raise ValueError(f"Invalid ship plate: {path}")
                self.mark(path)

    def render(self, first, last):
        if 42 <= first < 210:
            lo, hi = first - 42, last - 42
            self.rays("external", lo, hi)
            self.ship(lo, hi)
        elif 210 <= first < 450:
            lo, hi = first - 210, last - 210
            self.rays("cabin", lo, hi)
            for i in keys_for(lo, hi, self.cfg["rays"]["LIGHT_STRIDE"]):
                self.light(i)
        self.run(f"compose-{first:04}-{last:04}", sys.executable, S / "compose_film.py",
                 "--dir", self.d, "--frames-out", self.cut, "--width", WIDTH, "--span", first, last,
                 "--ship", self.d / "ship/frames", "--font-serif", self.fonts[0], "--font-sans",
                 self.fonts[1], "--font-index", self.index, "--credit-music")
        for i in range(first, last + 1):
            p = self.cut / f"{i:04}.png"
            frame = cv2.imread(str(p), -1)
            if frame is None or frame.shape != (HEIGHT, WIDTH, 3) or not frame.any():
                raise ValueError(p)
            self.mark(p)

    def encode(self):
        final = self.d / "flyby_960.mp4"
        report_path = self.d / "validation.json"
        if self.valid(final) and self.valid(report_path):
            print(f"Verified video reused: {final}", flush=True)
            return
        tmp = self.d / "pending.mp4"
        self.run("encode", self.ffmpeg, "-nostdin", "-y", "-framerate", FPS, "-start_number", 0,
                 "-i", self.cut / "%04d.png", "-i", SCORE, "-t", 20, "-c:v", "libx264",
                 "-threads:v", self.args.threads, "-preset", "fast", "-crf", 18,
                 "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
                 "-colorspace", "bt709", "-color_trc", "bt709", "-color_primaries", "bt709",
                 "-c:a", "aac", "-b:a", "192k", "-metadata",
                 "comment=Decoherence by Scott Buckley | CC BY 4.0 | https://www.scottbuckley.com.au/library/decoherence/ | excerpt, level adjustment and fades",
                 "-movflags", "+faststart", tmp)
        report = validate_video(tmp, self.ffmpeg, self.ffprobe)
        report["sha256"] = digest(tmp)
        tmp.replace(final)
        save(report_path, report)
        self.mark(final, report_path)

    def execute(self):
        wanted = {"single": [self.args.frame], "proof": PROOF, "full": range(FRAMES)}[self.args.mode]
        missing = {i for i in wanted if not self.valid(self.cut / f"{i:04}.png")}
        print(f"{len(wanted)-len(missing)}/{len(wanted)} verified frames reused", flush=True)
        if missing:
            for name in ("flyby_960.mp4", "validation.json"):
                self.hashes.pop(name, None)
            save(self.record, self.hashes)
            self.run("plan", self.node, S / "plan.mjs")
        for lo, hi in spans(missing, self.cfg["batch"]):
            self.render(lo, hi)
        if self.args.mode == "full":
            self.encode()
        print("Complete", self.d, flush=True)


if __name__ == "__main__":
    os.chdir(ROOT)
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("output/hpc-test"))
    parser.add_argument("--mode", choices=("single", "proof", "full"), default="single")
    parser.add_argument("--frame", type=int, default=330)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if min(args.threads, args.jobs) < 1 or not 0 <= args.frame < FRAMES:
        parser.error("invalid CPU count or frame index")
    try:
        with output_lock(args.output.resolve()):
            try:
                pipeline = Pipeline(args)
            except (KeyError, OSError, ValueError, subprocess.CalledProcessError) as err:
                raise SetupError(str(err)) from err
            pipeline.execute()
    except SetupError as err:
        parser.error(str(err))
