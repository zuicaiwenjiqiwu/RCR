"""Staged Beyond the Horizon renderer. Run as python -m productions.beyond_the_horizon.render."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2
import numpy as np

from rcr.execution import output_lock
from engines.kerr_infall import backends
from engines.kerr_infall import physics
from .rendering.fields import Fields, digest, fingerprint, save, save_png, valid
from .timeline import CONFIG, ROOT, proof_indices, read_config


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=CONFIG)
    p.add_argument("--profile", default="draft", choices=["smoke","draft","preview","test","final"])
    p.add_argument("--output", type=Path, default=Path("output/beyond"))
    p.add_argument("--mode", choices=["plan","single","proof","full","encode"], default="single")
    p.add_argument("--frame", type=int)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int)
    p.add_argument("--backend", choices=["cpu","opencl"], default="cpu")
    p.add_argument("--precision", choices=["fp64","mixed","fp32"], default="fp64")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--stage", choices=["all","physics","composite"], default="all")
    p.add_argument("--layers", action="store_true", help="Keep individual movie layers")
    p.add_argument("--cabin", choices=["three-port", "panoramic", "spherical"], default="three-port",
                   help="Observe through the legacy three-port cell or a continuous glass canopy")
    p.add_argument("--no-hud", action="store_true")
    p.add_argument("--blue-grade", type=float, default=.35)
    args = p.parse_args(argv)
    if args.backend == "cpu" and args.precision != "fp64":
        p.error("Reference NumPy backend is fp64; select --backend opencl for other precisions")
    if not (1 <= args.jobs <= 128 and 1 <= args.threads <= 256 and 0 <= args.blue_grade <= 1):
        p.error("Invalid worker count, thread count or grade")
    if args.mode != "single" and args.frame is not None:
        p.error("--frame applies to --mode single only")
    if args.mode != "full" and (args.start != 0 or args.end is not None):
        p.error("Use --start/--end only with --mode full")
    if args.mode == "encode" and args.stage == "physics":
        p.error("Film encoding requires both a complete physical and composited sequence")
    return args


def select(args, cfg):
    fps = cfg["profiles"][args.profile]["fps"]
    n = fps * cfg["duration_s"]
    if args.mode == "single":
        seq = [args.frame if args.frame is not None else round(cfg["crossing_s"] * fps)]
    elif args.mode == "proof":
        seq = proof_indices(cfg, fps)
    elif args.mode == "full":
        seq = range(args.start, n if args.end is None else args.end)
    else:
        seq = range(n)
    if not seq or min(seq) < 0 or max(seq) >= n:
        raise ValueError(f"Select frames in [0, {n}); end is exclusive")
    return seq


def hashes(folder, suffixes):
    return {p.name: digest(p) for p in Path(folder).iterdir() if p.suffix in suffixes}


def scope(args, cfg):
    # Source hashes prevent stale fields across incompatible numerical changes.
    p = cfg["profiles"][args.profile]
    return dict(worldline=cfg["worldline"], rays=cfg["rays"] | cfg["accuracy"].get(args.profile, {}), profile=args.profile,
                clock=[cfg["crossing_s"],cfg["duration_s"]], camera=cfg["camera"],
                dimensions=p, backend=args.backend, precision=args.precision,
                opencl_device=os.getenv("RCR_CL_DEVICE","gpu") if args.backend=="opencl" else None,
                engine=hashes(Path(physics.__file__).parent, {".py"}),
                gpu={f: digest(Path(backends.__file__).parent / f)
                     for f in ("__init__.py","opencl/opencl.py","opencl/ks.cl")},
                grid=digest(ROOT/"engines/kerr_infall/rendering/__init__.py"),
                projection=digest(ROOT/"pipelines/imaging/projection.py"),
                mapping=digest(Path(__file__).parent/"timeline/__init__.py"),
                field_code=digest(Path(__file__).parent/"rendering/fields.py"))


def display(rgb):
    """Fixed preview transform; no movie layer/grade or exposure adaptation."""
    x = np.maximum(rgb, 0.)
    return np.rint(255*(x / (1+x))**(1/2.2)).astype(np.uint8)


class Renderer:
    def __init__(self, args):
        self.args = args
        self.out = args.output.resolve()
        cfg = self.cfg = read_config(args.config)
        self.indices = select(args, cfg)
        self.p = cfg["profiles"][args.profile]
        self.scene = scope(args, cfg)
        self.key = fingerprint(self.scene)
        manifest = self.out / "production_config.json"
        if manifest.exists():
            old = json.loads(manifest.read_text(encoding="utf8"))
            if old.get("key") != self.key:
                raise ValueError("Incompatible physics/configuration: choose a fresh --output")
        elif any((self.out / name).exists() for name in ("cut", "panorama", "verified.json", "manifest.json")):
            raise ValueError("Refusing to mix previous render outputs; choose a fresh --output")
        w = physics.solve_worldline(**cfg["worldline"])
        self.fields = Fields(self.out, cfg, args.profile, w, args.backend,
                             args.precision, self.key, args.jobs)
        save(manifest, dict(key=self.key, scene=self.scene, config=cfg, frames=self.fields.count,
                            tau_horizon_M=w.tau_horizon, tau_end_M=w.tau_end,
                            crossing_frame=round(cfg["crossing_s"] * self.p["fps"]),
                            view_source="per-frame-directional",
                            directional_resolution=[self.p[k]//self.p.get("direction_scale",1)
                                                    for k in ("width","height")]))
        self.film = None

    def setup_film(self):
        from productions.beyond_the_horizon.composition import film
        self.film = film
        self.cabin = self.out / "cockpit"
        t = time.perf_counter()
        film.prepare_cabin(self.cabin, width=self.p["cabin_width"],
                           samples=self.p["samples"], threads=self.args.threads, design=self.args.cabin)
        self.film_key = fingerprint(dict(physics=self.key, hud=not self.args.no_hud,
            grade=self.args.blue_grade, layers=self.args.layers,
            film=hashes(Path(film.__file__).parent, {".py"}),
            script=digest(Path(__file__)), transfer=digest(self.cabin / "transfer.json")))
        save(self.out / "composite_config.json", dict(key=self.film_key, hud=not self.args.no_hud,
             blue_grade=self.args.blue_grade, cabin=self.args.cabin, layers=self.args.layers,
             preparation_elapsed_s=time.perf_counter()-t))

    def products(self, i):
        name = f"{i:04}"
        return (self.out / "cut" / (name + ".png"),
                self.out / "physical_display" / (name + ".png"),
                self.out / "verified" / (name + ".json"))

    def complete(self, i):
        cut, view, marker = self.products(i)
        if not marker.is_file():
            return False
        try:
            saved = json.loads(marker.read_text(encoding="utf8"))
            if saved["key"] != self.film_key:
                return False
            return valid(marker, self.film_key, [cut, view, *[self.out / s for s in saved["inputs"]]])
        except (OSError, KeyError, ValueError, TypeError):
            return False

    def process(self, i):
        start = time.perf_counter()
        a, fields = self.args, self.fields
        if self.film and self.complete(i):
            return False
        fields.begin(i)
        state, pano, sky, inputs = fields.sample(i, a.stage == "composite")
        if self.film:
            t = time.perf_counter()
            cut, view, marker = self.products(i)
            state["blue_grade"] = a.blue_grade
            layers = self.out / "layers" / f"{i:04}" if a.layers else None
            image = self.film.composite(sky, state, hud=not a.no_hud, cabin=self.cabin,
                                        layers=layers, panorama=pano)
            if image.dtype != np.uint8 or image.shape != (self.p["height"], self.p["width"], 3):
                raise ValueError("Invalid film plate")
            save_png(cut, image)
            save_png(view, display(sky))
            save_png(self.out / "panorama_display" / view.name, display(pano))
            inputs.append(self.out / "panorama_display" / view.name)
            if layers is not None:
                inputs.extend(sorted(p for p in layers.rglob("*") if p.is_file()))
            save(marker, dict(key=self.film_key, inputs=[str(p.relative_to(self.out)) for p in inputs],
                              sha256=[digest(p) for p in (cut, view, *inputs)]))
            fields.timer["composite_s"] = time.perf_counter() - t
        fields.timer["total_s"] = time.perf_counter() - start
        timing = self.out / "metrics" / f"{i:04}.json"
        if fields.timer["reused_physics"] and timing.exists():
            previous = json.loads(timing.read_text(encoding="utf8"))
            for name in ("ray_s", "panorama_s", "failed_rays", "rays"):
                fields.timer[name] = previous[name]
            fields.timer["total_s"] += previous["ray_s"] + previous["panorama_s"]
        save(timing, fields.timer)
        return True

    def run(self):
        a, fields = self.args, self.fields
        try:
            if a.mode == "plan":
                save(self.out / "timeline.json", [fields.state(i) for i in self.indices])
                return
            if a.stage != "physics":
                self.setup_film()
            if a.mode != "encode":
                rendered = 0
                for i in self.indices:
                    rendered += self.process(i)
                    if i % 12 == 0 or len(self.indices) < 20:
                        print(f"frame={i:04} stage={a.stage} processed={rendered}", flush=True)
                print(f"processed={rendered}, reused={len(self.indices)-rendered}")
            if self.film and a.mode in ("full", "encode") and len(self.indices) == fields.count:
                from .composition.video import encode
                if not all(self.complete(i) for i in self.indices):
                    raise ValueError("Incomplete sequence: render missing or incompatible frames first")
                encode(self)
        finally:
            fields.close()


def main(argv=None):
    args = parse(argv)
    cv2.setNumThreads(1)
    with output_lock(args.output.resolve()):
        Renderer(args).run()


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        print(f"Configuration/validation error: {exc}", file=sys.stderr)
        raise SystemExit(2)
