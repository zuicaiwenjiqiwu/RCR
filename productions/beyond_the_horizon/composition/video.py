"""Publish complete, decodable MP4s only; preserve the ungraded EXRs."""
import json
from pathlib import Path
import subprocess
import time

from rcr.execution import executable
from ..rendering.fields import digest, save


from pipelines.encoding import validate


def encode(renderer):
    a, p, out = renderer.args, renderer.p, renderer.out
    fps, frames = p["fps"], renderer.fields.count
    ffmpeg = executable("RCR_FFMPEG", "ffmpeg")
    ffprobe = executable("RCR_FFPROBE", "ffprobe")
    audio = out / "sound.wav"
    begin = time.perf_counter()
    renderer.film.audio(audio, duration=renderer.cfg["duration_s"], crossing=renderer.cfg["crossing_s"])
    main = dict(final="final_video", test="test_video", draft="preview_video",
                preview="preview_video", smoke="smoke_video")[a.profile]
    outputs = {}
    for sequence, name, w, h in (
            ("cut", main, p["width"], p["height"]),
            ("physical_display", "physics_only_video", p["width"], p["height"]),
            ("panorama_display", "panorama_video", p["pano_width"], p["pano_width"]//2)):
        sound = sequence == "cut"
        movie = out / (name + ".mp4")
        tmp = out / (name + ".pending.mp4")
        cmd = [ffmpeg, "-nostdin", "-v", "error", "-y", "-framerate", str(fps),
               "-start_number", "0", "-i", str(out / sequence / "%04d.png")]
        if sound:
            cmd += ["-i", str(audio), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "192k"]
        cmd += ["-t", str(frames/fps), "-c:v", "libx264", "-threads", str(a.threads),
                "-crf", "15", "-preset", "fast", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                "-metadata", "title=" + renderer.cfg["title"] + " / " + a.profile,
                "-metadata", f"comment=RCR {a.profile}; {renderer.key}; presentation transform, not raw HDR",
                str(tmp)]
        subprocess.run(cmd, check=True)
        outputs[movie.name] = validate(tmp, fps, frames, w, h, sound, ffmpeg, ffprobe)
        tmp.replace(movie)
    statuses = {}
    for kind in ("panorama","perspective"):
        entries = [json.loads(file.read_text(encoding="utf8")) for file in
                   sorted((out / "diagnostics" / kind).glob("[0-9]*.json"))]
        counts = [sum(e["counts"][idx] for e in entries) for idx in range(6)]
        statuses[kind] = dict(grids=len(entries), counts=counts,
                              failed_rays=sum(counts[4:]), total_rays=sum(counts))
    report = dict(profile=a.profile, frames=frames, fps=fps, movies=outputs,
                  physics_key=renderer.key, film_key=renderer.film_key,
                  diagnostics=statuses, encode_and_verify_s=time.perf_counter()-begin)
    save(out / "validation.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
