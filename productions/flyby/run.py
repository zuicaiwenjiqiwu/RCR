"""Launch the self-contained RCR flyby staging from this repository root."""
import argparse,json,math,os,shutil,subprocess,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
os.chdir(ROOT)
os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR','1')
p=argparse.ArgumentParser()
p.add_argument('--mode',choices=('scout','proof','full'),default='scout')
p.add_argument('--output',required=True,type=Path)
p.add_argument('--blender',default=os.getenv('RCR_BLENDER'))
p.add_argument('--node',default='node')
p.add_argument('--ffmpeg',default='ffmpeg')
p.add_argument('--width',type=int,default=640)
p.add_argument('--ray-step',type=float,default=.105)
p.add_argument('--ray-level',type=int,choices=(0,1,2),default=1)
p.add_argument('--jobs',type=int,default=8)
p.add_argument('--threads',type=int,default=5)
p.add_argument('--cabin-rate',type=float,default=28000)
p.add_argument('--exterior-rate',type=float,default=11500)
p.add_argument('--light-width',type=int,default=None)
p.add_argument('--light-stride',type=int,default=12)
p.add_argument('--light-samples',type=int,default=24)
p.add_argument('--ship-samples',type=int,default=8)
p.add_argument('--exposure-cabin',type=float,default=1.09)
p.add_argument('--exposure-exterior',type=float,default=1.15)
p.add_argument('--bloom',type=float,default=.032)
p.add_argument('--font-serif',type=Path);p.add_argument('--font-sans',type=Path);p.add_argument('--font-index',type=int,default=2)
p.add_argument('--score',type=Path,help="Optional 20 s music file. This package's included score excerpt carries the matching credit.")
a=p.parse_args()
out=a.output.resolve()
if not out.is_relative_to(ROOT/'output') or out==ROOT/'output':
 p.error('choose a fresh subdirectory of output/')
if out.exists() and any(out.iterdir()):p.error('choose a new empty output subdirectory')
if a.width<256 or a.width>1920 or a.width%32 or a.light_width not in (None,a.width) or not 1<=a.light_stride<=12 or not .025<=a.ray_step<=.2:
 p.error('light width must equal output width; widths must be multiples of 32; light stride 1–12; ray step .025–.2')
if any(x<1 for x in (a.jobs,a.threads,a.light_samples,a.ship_samples)) or not all(
 math.isfinite(x) for x in (a.cabin_rate,a.exterior_rate,a.exposure_cabin,a.exposure_exterior,a.bloom)) or min(a.cabin_rate,a.exterior_rate)<=0 or a.bloom<0:
 p.error('invalid thread count, samples, rate or exposure')
proof=a.mode=='proof'
if proof and 120%a.light_stride:p.error('proof requires key 120')
if a.mode!='scout':
 if not a.blender or not (Path(a.blender).is_file() or shutil.which(a.blender)):p.error('set --blender to your Blender executable')
 if not proof and not (Path(a.ffmpeg).is_file() or shutil.which(a.ffmpeg)):p.error('set --ffmpeg to ffmpeg')
 if a.score and not a.score.is_file():p.error('music file not found')
 if a.score and a.score.name!='Decoherence_Flyby_20s.wav':p.error('the credit card expects the supplied licensed excerpt; omit --score for silent rendering')
out.mkdir(parents=True,exist_ok=True)
env={**os.environ,'RCR_SHORT_DIR':str(out),'RCR_WIDTH':str(a.width),'RCR_RAY_STEP':str(a.ray_step),
     'RCR_RAY_LEVEL':str(a.ray_level),'RCR_RAY_JOBS':str(a.jobs),'RCR_LIGHT_STRIDE':str(a.light_stride),
     'RCR_CABIN_RATE':str(a.cabin_rate),'RCR_EXTERIOR_RATE':str(a.exterior_rate)}
env['BLENDER_USER_RESOURCES']=str(out/'blender-config')
def run(*cmd):
 print('+',*(str(x) for x in cmd),flush=True)
 subprocess.run([str(x) for x in cmd],env=env,check=True)
short=ROOT/'productions'/'flyby'
run(a.node,short/'timeline/plan.mjs')
for shot, count in (('external',168),('cabin',240)):
 if a.mode=='scout':
  run(a.node,short/'rendering/render_layers.mjs',shot,'scout')
 else:
  sample=108 if shot=='external' else 120
  for i in ([sample] if proof else range(0,count,36)):
   env.update(RCR_FIRST=str(i),RCR_LAST=str(i if proof else min(count-1,i+35)))
   run(a.node,short/'rendering/render_layers.mjs',shot,'full')
  env.pop('RCR_FIRST',None);env.pop('RCR_LAST',None)
if a.mode=='scout':
 import numpy as np
 from PIL import Image
 canvas=Image.new('RGB',(1280,288))
 for k,shot in enumerate(('external','cabin')):
  for j,f in enumerate(sorted((out/(shot+'-scout')).glob('*/meta.json'))):
   m=json.loads(f.read_text());rgba=np.fromfile(f.parent/'bg.rgb',np.float32).reshape(m['height'],m['width'],3)
   tone=np.clip(rgba*2.2,0,None);tone=tone/(1+tone)
   srgb=np.where(tone<=.0031308,12.92*tone,1.055*tone**(1/2.4)-.055)
   canvas.paste(Image.fromarray(np.rint(255*srgb).astype('uint8')),(j*256,144*k))
 canvas.save(out/'scout.png')
 print(out/'scout.png')
else:
 C=[sys.executable,short/'rendering/cabin_foreground.py','--blender',a.blender,'--dir',out,'--threads',a.threads]
 if proof:C+=['--key',120]
 run(*C,'--width',a.width,'--stride',a.light_stride,'--samples',a.light_samples)
 run(a.blender,'-b','--factory-startup','-t',a.threads,'--python-exit-code',1,'-P',short/'rendering/flyby_ship.py','--',
     out/'ship','render','--width',a.width,'--height',a.width*9//16,'--samples',a.ship_samples,
     *(['--first',108,'--last',108] if proof else []))
 v=[sys.executable,short/'composition/compose_film.py','--dir',out,'--ship',out/'ship'/'frames','--frames-out',out/'cut',
    '--width',a.width,'--exposure-cabin',a.exposure_cabin,'--exposure-exterior',a.exposure_exterior,'--bloom',a.bloom,
    '--font-index',a.font_index]
 if a.font_serif:v+=['--font-serif',a.font_serif]
 if a.font_sans:v+=['--font-sans',a.font_sans]
 if a.score:v+=['--credit-music']
 if proof:v+=['--proof']
 run(*v)
 if proof:sys.exit(0)
 v=[a.ffmpeg,'-nostdin','-y','-hide_banner','-loglevel','error','-framerate',24,'-i',out/'cut'/'%04d.png']
 if a.score:v+=['-i',a.score,'-c:a','aac','-b:a','192k','-metadata','comment=Decoherence by Scott Buckley | CC BY 4.0 | https://www.scottbuckley.com.au/library/decoherence/ | excerpt with fades']
 else:v+=['-an']
 v+=['-t','20','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-c:v','libx264','-preset','slow','-crf',17,'-color_range','tv','-colorspace','bt709','-color_trc','bt709','-color_primaries','bt709','-movflags','+faststart',out/'flyby_preview.mp4']
 run(*v)
 run(a.ffmpeg,'-v','error','-xerror','-i',out/'flyby_preview.mp4','-f','null','-')
 print(out/'flyby_preview.mp4')
