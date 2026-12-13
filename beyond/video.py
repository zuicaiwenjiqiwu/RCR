"""Publish complete, decodable MP4s only; preserve the ungraded EXRs."""
import json
from pathlib import Path
import subprocess
import time

from tools.short.cluster import executable
from .fields import digest, save


def validate(path, fps, frames, width, height, sound, ffmpeg, ffprobe):
    info = json.loads(subprocess.check_output([
        ffprobe, "-v", "error", "-count_frames", "-show_entries",
        "stream=codec_type,codec_name,width,height,avg_frame_rate,nb_read_frames,duration,start_time:"
        "format=duration", "-of", "json", str(path)]))
    streams = info["streams"]
    v = streams[0]
    if (len(streams) != 1 + int(sound) or (sound and streams[1]["codec_name"] != "aac")
            or v["codec_name"] != "h264" or v["width"] != width or v["height"] != height
            or v["avg_frame_rate"] != f"{fps}/1" or int(v["nb_read_frames"]) != frames
            or any(abs(float(s["start_time"])) > .001 or
                   abs(float(s["duration"]) - frames/fps) > .002 for s in streams)
            or abs(float(info["format"]["duration"]) - frames/fps) > .002):
        raise ValueError(f"{path.name}: incorrect streams: {info}")
    subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-xerror", "-i", str(path),
                    "-map","0","-f","null","-"], check=True)
    return dict(sha256=digest(path), bytes=path.stat().st_size, **info)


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
