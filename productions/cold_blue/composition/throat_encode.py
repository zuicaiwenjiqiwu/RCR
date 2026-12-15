"""Finish 600 independently traced P1 PNG frames, title/fade and lossless score.

Run python -m productions.cold_blue.composition.throat_encode. Requires FFmpeg + ffprobe on PATH,
a Chinese font (RCR_TITLE_CJK; optionally specify RCR_TITLE_INDEX),
and optionally RCR_TITLE_LATIN. The input PNGs are never modified.
"""
import argparse
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import wave

from PIL import Image, ImageDraw, ImageFont

ROOT = Path('output/beyond-the-throat-p01')


def font(kind, size):
    defaults = {
        'CJK': ['/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc',
                'C:/Windows/Fonts/simsun.ttc', 'C:/Windows/Fonts/msyh.ttc'],
        'LATIN': ['/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
                  'C:/Windows/Fonts/arial.ttf'],
    }
    name = os.getenv('RCR_TITLE_' + kind) or next((p for p in defaults[kind]
                                                  if Path(p).is_file()), None)
    if not name:
        raise FileNotFoundError(f'Set RCR_TITLE_{kind} to a suitable font path')
    index = 0
    if kind == 'CJK':
        index = int(os.getenv('RCR_TITLE_INDEX', '2' if 'CJK-' in name and
                               name.endswith('.ttc') else '0'))
    return ImageFont.truetype(name, size, index=index)


@lru_cache(maxsize=4)
def title(size):
    w, h = [v*3 for v in size]
    card = Image.new('RGB', (w, h))
    draw = ImageDraw.Draw(card)
    for text, face, height, dy, tracking, color in (
        ('彼岸', 'CJK', .14, .45, .036, '#fceacd'),
        ('BEYOND THE THROAT', 'LATIN', .034, .600, .012, '#d6c4a7')):
        f = font(face, round(h*height))
        spaces = h * tracking
        lengths = [draw.textlength(c, font=f) for c in text]
        x = (w - sum(lengths) - (len(text)-1)*spaces) / 2
        box = f.getbbox(text)
        y = h*dy - (box[3] + box[1])/2
        for c, length in zip(text, lengths):
            draw.text((x,y),c,font=f,fill=color)
            x += length + spaces
    return card.resize(size, Image.Resampling.LANCZOS)


def finish(image, frame):
    """One final second only. No compositing at the transit or turn."""
    if frame <= 576:
        return image
    from ..timeline.throat_timeline import state_at
    state = state_at(frame)
    dark = Image.new('RGB', image.size)
    bg = Image.blend(image.convert('RGB'), dark, 1-state['fade'])
    letters = Image.blend(dark, title(image.size), state['title'])
    from PIL import ImageChops
    return ImageChops.screen(bg, letters)


def checksum(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def validate(mp4):
    info = json.loads(subprocess.check_output([
        'ffprobe','-v','error','-show_streams','-show_format','-count_frames',
        '-of','json',str(mp4)]))
    video, audio = info['streams']
    fields = {'codec_name':'h264', 'pix_fmt':'yuv420p','avg_frame_rate':'24/1',
              'r_frame_rate':'24/1','width':480,'height':270,'nb_read_frames':'600'}
    if not all(video.get(k) == v for k,v in fields.items()):
        raise ValueError(f'Invalid P1 video: {video}')
    if not (audio['codec_name']=='aac' and audio['sample_rate']=='48000'
            and audio['channels']==2):
        raise ValueError(f'Invalid P1 audio: {audio}')
    for obj in (video, audio, info['format']):
        if abs(float(obj['duration'])-25) > .001 or abs(float(obj['start_time'])) > .001:
            raise ValueError(f'Invalid duration/start: {obj}')
    subprocess.run(['ffmpeg','-nostdin','-v','error','-xerror','-i',str(mp4),
                    '-map','0','-f','null','-'],check=True)
    return {'video':fields,'audio':'AAC 48 kHz stereo','duration_s':25,
            'sha256':checksum(mp4),'bytes':mp4.stat().st_size, 'decoded_ok':True}


def encode(frames, pattern, wav, output):
    start = time.perf_counter()
    with wave.open(str(wav),'rb') as src:
        if (src.getnframes(),src.getframerate(),src.getnchannels()) != (1200000,48000,2):
            raise ValueError('Expected exactly 25 s of 48 kHz stereo')
    seq = [frames/(pattern % i) for i in range(600)]
    if len(set(seq)) != 600 or not all(p.is_file() for p in seq):
        raise ValueError('Expected 600 unique frame paths numbered 0 through 599')
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix('.partial.mp4')
    cmd = ['ffmpeg','-nostdin','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
           '-s','480x270','-framerate','24','-i','pipe:0','-i',str(wav),'-map','0:v','-map','1:a',
           '-vf','scale=in_range=full:out_range=limited:out_color_matrix=bt709,format=yuv420p',
           '-c:v','libx264','-threads','3','-preset','medium','-crf','14','-tune','grain',
           '-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',
           '-c:a','aac','-b:a','192k','-movflags','+faststart',
           '-metadata','title=彼岸 | Beyond the Throat',
           '-metadata','comment=RCR V2 | P1 | original synthesized score',str(tmp)]
    images = hashlib.sha256()
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        try:
            for i,path in enumerate(seq):
                with Image.open(path) as image:
                    if image.format!='PNG' or image.size!=(480,270):
                        raise ValueError(f'Invalid frame: {path}')
                    img = image.convert('RGB')
                raw = img.tobytes()
                images.update(raw)
                proc.stdin.write(raw if i<=576 else finish(img, i).tobytes())
        except BaseException:
            proc.kill()
            raise
        finally:
            proc.stdin.close()
        if proc.wait():
            raise RuntimeError('FFmpeg encoding failed')
    report = validate(tmp)
    report.update(raw_rgb_sha256=images.hexdigest(),score_sha256=checksum(wav),
                  encode_and_verify_s=round(time.perf_counter()-start,3))
    tmp.replace(output)
    output.with_suffix('.validation.json').write_text(json.dumps(report,indent=2)+'\n',
                                                      encoding='utf-8')
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--frames',type=Path,default=ROOT/'p1')
    ap.add_argument('--pattern',default='%04d.png')
    ap.add_argument('--wav',type=Path,default=ROOT/'score.wav')
    ap.add_argument('--output',type=Path,default=ROOT/'Beyond-the-Throat-P1.mp4')
    args = ap.parse_args()
    print(json.dumps(encode(**vars(args)),indent=2))


if __name__ == '__main__':
    main()
