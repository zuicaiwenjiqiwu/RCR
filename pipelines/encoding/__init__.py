import json
import subprocess
from rcr.io import digest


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
