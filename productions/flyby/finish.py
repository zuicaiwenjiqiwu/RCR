"""Resume with 'python productions/flyby/finish.py motion' or '... full'."""
import json,sys,os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import native_batches as r
from native_batches import D,L,S,run,batch,verify,sha,stamp,cv2
score=Path('assets/audio/Decoherence_Flyby_20s.wav')
fonts=[Path(os.environ.get('RCR_FONT_'+kind, Path(os.getenv('WINDIR','C:/Windows'))/'Fonts'/name))
       for kind,name in [('SERIF','simsun.ttc'),('SANS','msyh.ttc')]]
font_index=int(os.getenv('RCR_FONT_INDEX','0'))
def render_all():
 def backgrounds():
  for shot,n in [('cabin',240),('external',168)]:
   for start in range(0,n,24):batch(shot,start,min(n-1,start+23))
 with ThreadPoolExecutor(2) as pool:
  worker=pool.submit(backgrounds)
  for i in range(0,168,24):batch('ship',i,i+23)
  for i in [*range(0,240,12),239]:
   while not (L/f'cabin-{i:04}.json').exists():
    if worker.done():worker.result();break
    r.time.sleep(3)
   batch('light',i,i)
  worker.result()

def compose(lo,hi):
 label=f'cut-{lo:04}-{hi:04}'
 marker=L/(label+'.json')
 files=[D/'cut'/f'{i:04}.png' for i in range(lo,hi+1)]
 deps=[S/'composition/compose_film.py',*fonts,score,Path(__file__)]
 for i in range(lo,hi+1):
  if 42<=i<210:
   deps.extend([L/f'{k}-{i-42:04}.json' for k in ['external','ship']])
  if 210<=i<450:
   j=i-210
   deps.append(L/f'cabin-{j:04}.json')
   for key in {j//12*12,min(239,(j+11)//12*12)}:deps.append(L/f'light-{key:04}.json')
 inputs={str(x):sha(x) for x in set(deps)}
 inputs["font_index"]=font_index
 if marker.exists() and all(x.exists() for x in files):
  if json.loads(marker.read_text())==dict(inputs=inputs,png=[sha(x) for x in files]):return
 run(label,[sys.executable,S/'composition/compose_film.py','--dir',D,'--ship',D/'ship/frames','--frames-out',D/'cut','--width',1920,'--exposure-cabin',1.09,'--exposure-exterior',1.15,'--bloom',.032,'--font-index',font_index,'--font-serif',fonts[0],'--font-sans',fonts[1],'--credit-music','--span',lo,hi])
 for x in files:
  if cv2.imread(str(x),-1).shape!=(1080,1920,3):raise ValueError(x)
 stamp(marker,dict(inputs=inputs,png=[sha(x) for x in files]))

def encode(name,start,count,audio=False):
 args=['ffmpeg','-hide_banner','-nostdin','-y','-framerate',24,'-start_number',start,'-i',D/'cut/%04d.png']
 if audio:
  args+=['-i',score,'-c:a','aac','-b:a','192k','-metadata','comment=Decoherence by Scott Buckley | CC BY 4.0 | https://www.scottbuckley.com.au/library/decoherence/ | 20s excerpt with level adjustment and fades']
 args+=['-t',count/24,'-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-c:v','libx264','-preset','slow','-crf',17,'-color_range','tv','-colorspace','bt709','-color_trc','bt709','-color_primaries','bt709','-movflags','+faststart',D/(name+'.mp4')]
 run(name,args)

if __name__=='__main__':
 r.config=r.setup()
 if sys.argv[1:]==['motion']:
  for k,a,b in [('external',84,107),('ship',84,107),('cabin',96,120)]:batch(k,a,b)
  for i in (96,108,120):batch('light',i,i)
  for name,start in [('external',126),('cabin',306)]:
   compose(start,start+23)
   encode(name+'-motion',start,24)
 elif sys.argv[1:]==['full']:
  render_all()
  for start,end in [(0,41),(42,209),(210,449),(450,479)]:
   for i in range(start,end+1,24):compose(i,min(end,i+23))
  encode('flyby_1080p',0,480,True)
 else:raise SystemExit('choose motion or full')
