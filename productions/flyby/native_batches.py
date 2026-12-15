"""CPU-only native flyby. Run from repo root with RCR_BLENDER set."""
import hashlib, json, os, subprocess, sys, time, shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
os.environ['OPENCV_IO_ENABLE_OPENEXR']='1'
import cv2, numpy as np
D=Path(os.environ.get('RCR_NATIVE_OUTPUT','output/flyby-native-1080')).resolve()
if Path('output').resolve() not in D.parents:raise ValueError('Choose a subdirectory under output/')
S=Path('productions/flyby')
B=shutil.which(os.getenv('RCR_BLENDER','blender'))
L=D/'logs'
L.mkdir(parents=True,exist_ok=True)
settings=dict(WIDTH=1920,RAY_STEP=.085,RAY_LEVEL=2,RAY_JOBS=6,LIGHT_STRIDE=12,CABIN_RATE=28000,EXTERIOR_RATE=11500)
env={**os.environ,**{'RCR_'+k:str(v) for k,v in settings.items()},'RCR_SHORT_DIR':str(D),'RCR_RESUME':'0','RCR_DEVICE':'CPU','BLENDER_USER_RESOURCES':str(D/'blender-config')}
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def stamp(p,data):
 tmp=p.with_suffix('.tmp')
 tmp.write_text(json.dumps(data,indent=2))
 tmp.replace(p)
def run(label,args,**extra):
 t=time.monotonic()
 with (L/(label+'.log')).open('a') as log:
  print(time.ctime(),args,extra,file=log,flush=True)
  subprocess.run(list(map(str,args)),env={**env,**extra},stdout=log,stderr=subprocess.STDOUT,check=True)
 dt=round(time.monotonic()-t,2)
 print(time.ctime(),label,dt,flush=True)
 with (L/'timing.txt').open('a') as f:print(label,dt,file=f)
def setup():
 if not B:raise RuntimeError("Set RCR_BLENDER to a Blender executable")
 files=[S/x for x in ['timeline/plan.mjs','../../pipelines/blender/cycles_device.py','rendering/render_layers.mjs','rendering/flyby_ship.py','rendering/cabin_foreground.py']]+list(Path('engines/kerr').rglob('*.js'))+[Path(x) for x in ('pipelines/blender/cycles.py','assets/spacecraft/observation_window.blend','engines/kerr/examples/observation_window.json','engines/kerr/examples/inclined.json',B,__file__)]
 cfg=dict(settings=settings,ship=48,cabin=64,threads=6,node=subprocess.check_output(['node','-v'],text=True).strip(),sources={str(p):sha(p) for p in files})
 path=D/'render.json'
 if path.exists() and json.loads(path.read_text())!=cfg:raise RuntimeError('Configuration changed; use a fresh directory')
 stamp(path,cfg)
 run('plan',['node',S/'timeline/plan.mjs'])
 for shot in ['external','cabin']:
  ref=D/'baseline'/(shot+'.json')
  if ref.exists() and sha(ref)!=sha(D/ref.name):raise ValueError('Trajectory mismatch')
 return sha(path)
def outputs(kind,i):
 if kind=='ship':return [D/'ship/frames'/f'{i:04}.png']
 if kind=='light':return [D/'cabin-light'/f'{i:04}'/'fg0.exr']
 path=D/(kind+'-full')/f'{i:04}'
 return [path/'meta.json',path/'bg.rgb']+([path/'env.rgb'] if kind=='cabin' and (i%12==0 or i==239) else [])
def verify(kind,i,save=False):
 files=outputs(kind,i)
 marker=L/f'{kind}-{i:04}.json'
 if not save and (not marker.exists() or not all(p.is_file() for p in files)):return False
 info=dict(config=config,files={str(f.relative_to(D)):sha(f) for f in files})
 if not save:return info==json.loads(marker.read_text())
 if len(files)==1:
  a=cv2.imread(str(files[0]),-1)
  if a is None or a.shape!=(1080,1920,4) or not np.isfinite(a).all() or not a[:,:,3].any():raise ValueError(files)
 else:
  m=json.loads(files[0].read_text())
  if (m['width'],m['height'],m['i'])!=(1920,1080,i) or m['stats']['error'] or m.get('envStats',{}).get('error'):raise ValueError(files)
  for f in files[1:]:
   a=np.fromfile(f,np.float32)
   if a.size!=3*(1920*1080 if f.name=='bg.rgb' else 320*160) or not np.isfinite(a).all() or not a.any():raise ValueError(f)
 stamp(marker,info)
def batch(kind,lo,hi):
 missing=[i for i in range(lo,hi+1) if not verify(kind,i)]
 while missing:
  a=missing.pop(0)
  b=a
  while missing and missing[0]==b+1:b=missing.pop(0)
  label=f'{kind}-{a:04}-{b:04}'
  if kind=='ship':
   run(label,[B,'-b','--factory-startup','-t',6,'--python-exit-code',1,'-P',S/'rendering/flyby_ship.py','--',D/'ship','render','--width',1920,'--height',1080,'--samples',48,'--first',a,'--last',b])
  elif kind=='light':
   if a!=b or not verify('cabin',a):raise ValueError(a)
   # Use a fresh task directory; the Blender helper skips existing EXRs.
   folder=f'light-{a:04}-{time.time_ns()}'
   run(label,[sys.executable,S/'rendering/cabin_foreground.py','--blender',B,'--dir',D,'--threads',6,'--width',1920,'--key',a,'--stride',12,'--samples',64,'--output',folder])
   dst=outputs(kind,a)[0]
   dst.parent.mkdir(exist_ok=True,parents=True)
   (D/folder/f'{a:04}'/'fg0.exr').replace(dst)
   shutil.copyfile(D/folder/'cycles.log',L/(label+'-cycles.log'))
  else:run(label,['node',S/'rendering/render_layers.mjs',kind,'full'],RCR_FIRST=str(a),RCR_LAST=str(b))
  for i in range(a,b+1):verify(kind,i,True)
def test_rays():
 batch('cabin',96,120)
 batch('external',84,107)
def test_blender():
 batch('ship',84,107)
 for i in [96,108,120]:
  while not (L/f'cabin-{i:04}.json').exists():
   if rays.done():rays.result()
   time.sleep(2)
  batch('light',i,i)
if __name__=='__main__':
 config=setup()
 with ThreadPoolExecutor(2) as pool:
  rays=pool.submit(test_rays)
  test_blender()
  rays.result()
