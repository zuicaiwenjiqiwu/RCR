"""E49: resumable, fully traced 40 s ADM-SKS film preview (no invented capture)."""
import argparse
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
from time import perf_counter

import numpy as np
from PIL import Image

FPS = 24
SECONDS = 40
FRAMES = FPS * SECONDS
SCHEMA = 1


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def identity(args):
    # Hash sources and data that actually affect pixels, independent of doc-only commits.
    from experiments.binary_black_hole.round2_optics.run import SAMPLE
    root = Path(__file__).resolve().parents[3]
    exp = root / "experiments/binary_black_hole"
    files = {Path(__file__).resolve(), Path(SAMPLE).resolve()}
    for d in (exp/"film_scene", exp/"disk_transfer", root/"engines/binary_black_hole"):
        if d.is_dir():
            files.update(p for p in d.rglob("*") if p.suffix in {".py", ".cl", ".npz"})
    files.update(p for p in (exp/"film_scene.py",) if p.is_file())
    sources = {p.relative_to(root).as_posix(): sha(p) for p in sorted(files)}
    data = dict(schema=SCHEMA, width=args.width, height=args.width*9//16, fps=FPS, frames=FRAMES,
                step_M=args.step, budget_M=args.budget, model=args.model,
                device_type=args.device, device_match=args.match,
                wave_overlay=args.wave_overlay, samples_per_pixel=1,
                geometry="approximate ADM-SKS; no validated capture", source_sha256=sources)
    data["key"] = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    return data


def checked_frame(base, i, cfg):
    path = base/f"frame_{i:04d}.png"
    record = base/f"frame_{i:04d}.json"
    if not path.is_file() or not record.is_file():
        return None
    try:
        meta = json.loads(record.read_text(encoding="utf-8"))
        if (meta["key"] != cfg["key"] or meta["frame"] != i or sha(path) != meta["sha256"]
                or meta["sky_rays"] + meta["unresolved_rays"] != cfg["width"]*cfg["height"]
                or meta["invalid_rays"] != 0):
            return None
        with Image.open(path) as im:
            if im.size != (cfg["width"], cfg["height"]) or im.mode != "RGB":
                return None
            im.verify()
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return meta


def compose(values, status, bg, srgb):
    if not np.isin(status, [0, 1]).all():
        raise ValueError("Invalid trace: do not turn numerical failures into darkness")
    if bg.shape != (*status.shape, 3) or not np.isfinite(bg).all() or (bg<0).any():
        raise ValueError("Invalid background output")
    if np.any(bg[status!=1] != 0):
        raise ValueError("Sky is only defined for finite sky-sphere crossings")
    linear = values[..., :3]+bg
    if not np.isfinite(linear).all() or (linear < 0).any():
        raise ValueError("Invalid film radiance")
    return srgb(linear)


def render_frame(model, args, cfg, i):
    from experiments.binary_black_hole import film_scene
    from experiments.binary_black_hole.disk_transfer import run as transfer
    start = perf_counter()
    sec = i / FPS
    t = film_scene.time_at(sec)
    state = film_scene.camera(model,t,args.width)
    if state.shape != (cfg["height"], cfg["width"], 7):
        raise ValueError("Camera grid does not match requested resolution")
    v,s,info = transfer.render(model,t,state,args.budget,args.step,args.device,args.match,
                               "analytic", quality="film")
    counts = {str(k): int((s==k).sum()) for k in (0,1,4,5,6)}
    if any(counts[str(k)] for k in (4,5,6)):
        raise ValueError(f"frame {i} numerical errors: {counts}")
    bg = film_scene.background(v,s)
    picture = Image.fromarray(compose(v,s,bg,transfer.srgb))
    if args.wave_overlay:
        layer = film_scene.overlay(sec,cfg["width"],cfg["height"])
        picture = Image.alpha_composite(picture.convert("RGBA"),Image.fromarray(layer)).convert("RGB")
    report = dict(key=cfg["key"], frame=i, seconds=sec, time_M=float(t),
                  sky_rays=counts["1"], unresolved_rays=counts["0"], invalid_rays=0,
                  unresolved_lit_rays=int(np.count_nonzero((s==0)&(v[...,0]>0))),
                  mean_disk_linear=float(v[...,0].mean()), mean_sky_linear=float(bg.mean()),
                  backend=info, wall_s=perf_counter()-start)
    return picture, report


def publish_frame(base, i, picture, meta):
    path = base/f"frame_{i:04d}.png"
    temp = path.with_suffix(".tmp")
    picture.save(temp, format="PNG", compress_level=2)
    os.replace(temp, path)
    write_json(base/f"frame_{i:04d}.json", {**meta, "sha256":sha(path)})


def probe_movie(movie, config, ffprobe):
    data = json.loads(subprocess.check_output([
        ffprobe,"-v","error","-count_frames","-show_streams","-show_format","-of","json",str(movie)
    ], text=True))
    video = [s for s in data["streams"] if s["codec_type"]=="video"]
    audio = [s for s in data["streams"] if s["codec_type"]=="audio"]
    if (len(video)!=1 or len(audio)!=1 or video[0]["codec_name"]!="h264"
            or audio[0]["codec_name"]!="aac" or int(audio[0]["channels"])!=2
            or int(audio[0]["sample_rate"])!=48000 or abs(float(audio[0]["duration"])-SECONDS)>.1
            or int(video[0]["nb_read_frames"])!=config["frames"]
            or (video[0]["width"],video[0]["height"])!=(config["width"],config["height"])
            or Fraction(video[0]["avg_frame_rate"])!=config["fps"]
            or abs(float(data["format"]["duration"])-SECONDS)>.05):
        raise ValueError("Unexpected encoded streams or duration")
    return dict(duration_s=float(data["format"]["duration"]),frames=int(video[0]["nb_read_frames"]),
                fps=config["fps"],width=video[0]["width"],height=video[0]["height"],
                video_codec="h264",audio_codec="aac",sample_rate=48000,sha256=sha(movie),
                bytes=movie.stat().st_size)


def encode(out,cfg,ffmpeg,ffprobe):
    from experiments.binary_black_hole.film_scene import soundtrack
    base=out/"frames"
    records=[checked_frame(base,i,cfg) for i in range(FRAMES)]
    if any(x is None for x in records):
        missing=[i for i,x in enumerate(records) if x is None]
        raise ValueError(f"Refuse to encode {len(missing)} absent/invalid frames: {missing[:12]}")
    wave=out/"nr_sonification.wav"
    provenance=soundtrack(wave)
    target=out/"Echoes-of-Spacetime-preview.mp4"
    temp=target.with_suffix(".tmp.mp4")
    subprocess.run([ffmpeg,"-nostdin","-v","error","-y","-framerate",str(FPS),"-start_number","0",
                    "-i",str(base/"frame_%04d.png"),"-i",str(wave),"-map","0:v:0","-map","1:a:0",
                    "-t",str(SECONDS),"-c:v","libx264","-preset","fast","-crf","17",
                    "-pix_fmt","yuv420p","-c:a","aac","-b:a","160k","-movflags","+faststart",
                    "-metadata","comment=Approximate ADM-SKS; unresolved is not capture. NR h22: Wardell, Hinder & Bentivegna (2016), doi:10.5281/zenodo.155394, CC BY 4.0; adapted FFI and sonification.",
                    str(temp)],check=True)
    report=probe_movie(temp,cfg,ffprobe)
    # Decode both streams through FFmpeg over the entire film, not merely container metadata.
    subprocess.run([ffmpeg,"-nostdin","-v","error","-xerror","-i",str(temp),"-f","null","-"],check=True)
    report.update(key=cfg["key"],soundtrack=provenance,wave_overlay=cfg["wave_overlay"],
                  sky_rays=sum(r["sky_rays"] for r in records),
                  unresolved_rays=sum(r["unresolved_rays"] for r in records),
                  unresolved_lit_rays=sum(r["unresolved_lit_rays"] for r in records),
                  invalid_rays=0, rendered_frame_wall_s=sum(r["wall_s"] for r in records),
                  median_kernel_s=statistics.median(r["backend"]["kernel_s"] for r in records),
                  devices=sorted({r["backend"]["device"] for r in records}),
                  geometry=cfg["geometry"], model=cfg["model"],
                  source_sha256=cfg["source_sha256"])
    os.replace(temp,target)
    write_json(out/"validation.json",report)
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--width",type=int,default=256)
    parser.add_argument("--step",type=float,default=.25)
    parser.add_argument("--budget",type=float,default=80)
    parser.add_argument("--model",choices=["wide","v1"],default="wide")
    parser.add_argument("--device",choices=["gpu","cpu"],default="gpu")
    parser.add_argument("--match",default="")
    parser.add_argument("--wave-overlay",action="store_true")
    parser.add_argument("--start",type=int,default=0)
    parser.add_argument("--stop",type=int,default=FRAMES,help="exclusive")
    parser.add_argument("--encode",action="store_true",help="assemble and verify after rendering")
    parser.add_argument("--encode-only",action="store_true")
    parser.add_argument("--ffmpeg",default="ffmpeg")
    parser.add_argument("--ffprobe",default="ffprobe")
    args=parser.parse_args(argv)
    if (args.width<32 or args.width%32 or args.width>1920
            or not 0<=args.start<args.stop<=FRAMES):
        parser.error("width must be 32–1920 in multiples of 32; range must be within [0,960)")
    if not args.encode_only:
        from experiments.binary_black_hole.disk_transfer.run import Candidate, Orbit, SAMPLE
        model=Candidate(Orbit(SAMPLE),"adm",start={"wide":-12.,"v1":-8.}[args.model])
    out=args.output
    cfg=identity(args)
    base=out/"frames"
    base.mkdir(parents=True,exist_ok=True)
    conf=out/"config.json"
    if conf.exists():
        if json.loads(conf.read_text(encoding="utf-8"))!=cfg:
            parser.error("render settings/code changed; choose a new output path")
    else:
        write_json(conf,cfg)
    if not args.encode_only:
        start=perf_counter()
        reused=0
        for i in range(args.start,args.stop):
            if checked_frame(base,i,cfg) is not None:
                reused+=1
                continue
            image,meta=render_frame(model,args,cfg,i)
            publish_frame(base,i,image,meta)
            if i==args.start or (i+1)%24==0 or i==args.stop-1:
                print(f"frame={i:04d} sky={meta['sky_rays']} unresolved={meta['unresolved_rays']} total_wall_s={perf_counter()-start:.2f}",flush=True)
        print(f"completed range [{args.start},{args.stop}), reused={reused}",flush=True)
    if args.encode or args.encode_only:
        result=encode(out,cfg,args.ffmpeg,args.ffprobe)
        print(f"verified {result['frames']} frames in {result['duration_s']} s, {result['bytes']} bytes",flush=True)


if __name__=="__main__":
    main()
