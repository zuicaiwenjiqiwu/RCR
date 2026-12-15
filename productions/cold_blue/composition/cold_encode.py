"""Encode the complete native 1080p sequence; preserve original AAC score."""
import argparse, json, subprocess
from pathlib import Path
from PIL import Image,ImageChops
from ..rendering.cold_hpc import W,H,FPS,FRAMES

def smooth(x):
    x=max(0.,min(float(x),1.))
    return x*x*x*(10+x*(-15+6*x))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('frames',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    a.output.parent.mkdir(exist_ok=True,parents=True)
    seq=[a.frames/f'{i:04d}.png' for i in range(FRAMES)]
    key=(a.frames/'source.sha256').read_text().strip()
    for i,s in enumerate(seq):
        stats=json.loads(s.with_suffix('.json').read_text())
        if not s.is_file() or (stats['frame'],stats['width'],stats['height'],stats['unresolved'],stats['id'])!=(i,W,H,0,key):
            raise ValueError(f'Invalid frame {i}')
    with Image.open(Path(__file__).resolve().parents[3]/"assets/images/cold_blue.png") as im:
        card=im.convert("RGB")
    if card.size!=(W,H):
        raise ValueError("Wrong title size")
    black=Image.new('RGB',(W,H))
    audio=Path(__file__).resolve().parents[3]/'assets/audio/cold_blue.m4a'
    tmp=a.output.with_suffix('.partial.mp4')
    cmd=['ffmpeg','-nostdin','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24',
         '-s',f'{W}x{H}','-r',str(FPS),'-i','pipe:0','-i',str(audio),
         '-map','0:v:0','-map','1:a:0','-vf',
         'scale=in_range=full:out_range=limited:out_color_matrix=bt709,format=yuv420p',
         '-c:v','libx264','-threads','4','-preset','fast','-crf','16','-c:a','copy',
         '-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',
         '-movflags','+faststart','-metadata','title=彼岸 | Beyond the Throat',str(tmp)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        try:
            for i,path in enumerate(seq):
                with Image.open(path) as raw:
                    if raw.size!=(W,H) or raw.format!='PNG': raise ValueError(f'Invalid PNG {path}')
                    img=raw.convert('RGB')
                if i>576:
                    img=ImageChops.screen(Image.blend(black,img,1.-smooth((i-576)/23)),
                                          Image.blend(black,card,smooth((i-576)/13)))
                proc.stdin.write(img.tobytes())
        except BaseException:
            proc.kill()
            raise
        finally:
            proc.stdin.close()
        if proc.wait(): raise RuntimeError('FFmpeg failed')
    check=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_streams','-show_format','-of','json',str(tmp)]))
    v,s=check['streams']
    if (v['width'],v['height'],v['avg_frame_rate'],v['nb_read_frames'],s['codec_name']) != (W,H,'24/1','600','aac'):
        raise ValueError('Stream validation failed')
    if any(abs(float(x['duration'])-25)>.001 for x in (v,s,check['format'])):
        raise ValueError('Not 25 s')
    subprocess.run(['ffmpeg','-nostdin','-v','error','-xerror','-i',str(tmp),'-map','0','-f','null','-'],check=True)
    tmp.replace(a.output)
    a.output.with_suffix('.validation.json').write_text(json.dumps(check,indent=2)+'\n')
    print(a.output)
if __name__=='__main__': main()
