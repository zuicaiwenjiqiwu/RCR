"""Render light keyframes using the existing RCR Cycles adapter."""
import argparse, json, os, subprocess, time
from pathlib import Path
import cv2,numpy as np
def main():
 p=argparse.ArgumentParser();p.add_argument("--blender",required=True)
 p.add_argument("--dir",default="output/short");p.add_argument("--frames",type=int,default=240)
 p.add_argument("--stride",type=int,default=6);p.add_argument("--samples",type=int,default=28)
 p.add_argument("--threads",type=int,default=4)
 p.add_argument("--output",default="cabin-light")
 p.add_argument("--width",type=int,default=0)
 p.add_argument('--force',action='store_true')
 p.add_argument("--key",type=int)
 p.add_argument("--reference-only",action="store_true")
 p.add_argument("--wait-for-rays",action="store_true");a=p.parse_args()
 root=Path(a.dir).resolve(); src=root/"cabin-full";out=root/a.output
 out.mkdir(parents=True,exist_ok=True)
 os.environ['BLENDER_USER_RESOURCES']=str(out/'blender-resources')
 cfg=dict(samples=a.samples,denoise=False,asset=str(Path('assets/spacecraft/observation_window.blend').resolve()))
 keys=[0] if a.reference_only else sorted(set([*range(0,a.frames,a.stride),a.frames-1]))
 if a.key is not None:keys=[a.key]
 for offset in range(0,len(keys),5):
  batch=[]
  for i in keys[offset:offset+5]:
   e=src/f"{i:04}";folder=out/f"{i:04}"
   folder.mkdir(exist_ok=True)
   if not a.force and (folder/'fg0.exr').is_file() and (folder/'fg0.exr').stat().st_size>0: continue
   end=time.monotonic()+240
   while not (e/'meta.json').is_file():
    if not a.wait_for_rays or time.monotonic()>=end:raise RuntimeError('Missing environment '+str(i))
    time.sleep(1)
   m=json.loads((e/'meta.json').read_text())
   w=m['envWidth']; rgb=np.fromfile(e/'env.rgb',np.float32).reshape(w//2,w,3)
   if not np.isfinite(rgb).all() or not cv2.imwrite(str(folder/'env0.exr'),rgb[:,:,::-1]):raise RuntimeError('Invalid environment '+str(i))
   (folder/'plates.json').write_text(json.dumps(dict(index=i,fps=24,planes=[dict(width=a.width or m['width'],height=round((a.width or m['width'])*m['height']/m['width']),time=i,**m['op'])])))
   batch.append(dict(folder=str(folder)))
  if batch:
   manifest=out/'batch.json';manifest.write_text(json.dumps(dict(settings=cfg,jobs=batch)))
   with (out/'cycles.log').open('w') as log:
    subprocess.run([a.blender,'-b','--factory-startup','--disable-autoexec','--python-exit-code','1',
                    '-t',str(a.threads),'-P','pipelines/blender/cycles.py','--',str(manifest)],stdout=log,stderr=subprocess.STDOUT,check=True)
  print('Lighting keyframes processed:',min(offset+5,len(keys)),'/',len(keys),flush=True)
if __name__=='__main__':main()
