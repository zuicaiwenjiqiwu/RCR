"""Compose two RCR shots; a fixed cabin allows linear lighting interpolation."""
import argparse,bisect,json,math,sys
from pathlib import Path
import cv2,numpy as np
from PIL import Image, ImageDraw, ImageFont
p=argparse.ArgumentParser()
p.add_argument("--dir",default="output/short");p.add_argument("--ship",required=True,type=Path)
p.add_argument("--frames-out",type=Path,required=True)
p.add_argument("--font-serif",type=Path,default=Path('/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc'))
p.add_argument("--font-sans",type=Path,default=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'))
p.add_argument("--font-index",type=int,default=2)
p.add_argument("--credit-music",action="store_true")
p.add_argument("--lighting",default="cabin-light")
p.add_argument("--external-dir",default="external-full")
mode=p.add_mutually_exclusive_group()
mode.add_argument("--proof",action="store_true")
mode.add_argument("--span",type=int,nargs=2,metavar=("FIRST","LAST"),help="Inclusive film frame indices")
p.add_argument("--width",type=int,required=True)
p.add_argument("--exposure-cabin",type=float,default=1.09)
p.add_argument("--exposure-exterior",type=float,default=1.15)
p.add_argument("--bloom",type=float,default=.032)
a=p.parse_args()
root=Path(a.dir);out=a.frames_out;out.mkdir(parents=True,exist_ok=True)
def meta(shot,i):return json.loads((root/(a.external_dir if shot=='external' else 'cabin-full')/f'{i:04}'/'meta.json').read_text())
def bg(shot,i):
 m=meta(shot,i)
 if (m['width'],m['height'])!=(w,h):raise ValueError('Background resolution mismatch')
 return np.fromfile(root/(a.external_dir if shot=='external' else 'cabin-full')/f'{i:04}'/'bg.rgb',np.float32).reshape(m['height'],m['width'],3),m
w,h=a.width,a.width*9//16
if w%2 or h%2:raise ValueError('codec requires even dimensions')
def todisplay(linear,gain=2**1.15,bloom=.032):
 v=np.maximum(0,linear*gain)
 br=np.maximum(v-.62,0)
 if bloom:
  for scale in [.0045,.019]:
   v=v+.5*bloom*cv2.GaussianBlur(br,(0,0),max(.55,w*scale))
 x=v/(1+v)
 return np.where(x<=.0031308,12.92*x,1.055*x**(1/2.4)-.055).clip(0,1)
def tolinear(x):return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
def fromlinear(x):return np.where(x<=.0031308,x*12.92,1.055*x**(1/2.4)-.055).clip(0,1)
def write(i,v,fade=1):
 base=np.array([.013,.019,.032],dtype=np.float32)
 if not np.isfinite(v).all():raise ValueError('non-finite display frame')
 x=np.rint(255*(v*fade+base*(1-fade)).clip(0,1)).astype('uint8')
 pending=out/f'{i:04}.tmp.png'
 if not cv2.imwrite(str(pending),x[:,:,::-1]):raise OSError(i)
 pending.replace(out/f'{i:04}.png')
def ease(x):
 x=max(0.,min(1.,x));return x*x*(3-2*x)
def type_card(end=False):
 # Rasterize fonts and line art at 4x before area integration.
 scale=4
 W,H=w*scale,h*scale
 stroke=max(1,round(W/640))
 plate=Image.new('RGB',(W,H),(4,6,10));d=ImageDraw.Draw(plate)
 f=lambda s,serif=False:ImageFont.truetype(str(a.font_serif if serif else a.font_sans),max(6,round(s*W/640)),index=a.font_index)
 def label(x,y,t,s,c,serif=False,anchor='mm'):
  d.text((round(W*x),round(H*y)),t,font=f(s,serif),fill=c,anchor=anchor)
 cold=(148,176,203);soft=(218,226,232);gold=(218,167,112)
 if not end:
  rr=H*.32; x=W*.50;y=H*.48
  for i in range(3):
   z=rr+i*(W/640)*5
   d.arc((x-z,y-z,x+z,y+z),212+7*i,341-7*i,fill=(22+i*6,39+i*6,62+i*7),width=stroke)
   d.arc((x-z,y-z,x+z,y+z),27+10*i,126-5*i,fill=(16+i*3,29+i*4,45+i*5),width=stroke)
  label(.50,.35,'G E N E R A L   R E L A T I V I T Y   L A B',9,cold)
  label(.50,.53,'掠过黑洞',48,soft,True)
  label(.50,.691,'F L Y B Y',13,gold)
 else:
  d.line((int(W*.475),int(H*.31),int(W*.525),int(H*.31)),fill=gold,width=stroke)
  label(.50,.46,'RCR · 舱内与外景验证样片',17,soft)
  if a.credit_music:
   label(.50,.62,'Decoherence  ·  Scott Buckley  ·  CC BY 4.0',11,cold)
   label(.50,.69,'scottbuckley.com.au  ·  音乐节选',9,cold)
  else:label(.50,.62,'Kerr ray tracing  /  Blender',11,cold)
 return np.asarray(plate.resize((w,h),Image.Resampling.BOX),dtype=np.float32)/255
first,last=a.span or (0,479)
if not 0<=first<=last<480:p.error('invalid span')
def selected(offset,length,proof):
 if a.proof:return [proof] if proof is not None else []
 return range(max(0,first-offset),min(length,last-offset+1))
titles=selected(0,42,20)
if titles:t=type_card()
for i in titles:
 write(i,t,min(ease((i+1)/9),ease((42-i)/8)))
for i in selected(42,168,108):
 rgb,m=bg('external',i)
 v=todisplay(rgb,2**a.exposure_exterior,a.bloom)
 src=cv2.imread(str(a.ship/f'{i:04}.png'),-1)
 if src is None or src.shape!=(h,w,4):raise ValueError('Invalid ship '+str(i))
 alpha=src[:,:,3:4].astype('float32')/255
 hull=tolinear(src[:,:,2::-1].astype('float32')/255)*alpha
 v=fromlinear((tolinear(v)*(1-alpha)+hull).clip(0,1))
 write(42+i,v,ease((i+1)/13))
keys=sorted(int(x.parent.name) for x in (root/a.lighting).glob('*/fg0.exr'))
cabin=selected(210,240,120)
if cabin and (not keys or keys[0]>cabin[0] or keys[-1]<cabin[-1]):
 raise ValueError('Invalid cabin lighting coverage')

from functools import lru_cache
@lru_cache(maxsize=2)
def readfg(i):
 A=cv2.imread(str(root/a.lighting/f'{i:04}'/'fg0.exr'),-1)
 if A is None or A.shape!=(h,w,4) or not np.isfinite(A).all():
  raise ValueError('Invalid native cabin foreground '+str(i))
 return A
rail=[]
for i in cabin:
 b,m=bg('cabin',i)
 hi=bisect.bisect_left(keys,i)
 if keys[hi]==i:F=readfg(i)
 else:
  l,r=keys[hi-1],keys[hi]
  if r-l>12:raise ValueError('Missing intermediate key')
  t=(i-l)/(r-l)
  F=readfg(l)*(1-t)+t*readfg(r)
 exp=2**a.exposure_cabin
 v=todisplay(F[:,:,2::-1]+b*(1-F[:,:,3:4].clip(0,1)),gain=exp,bloom=a.bloom)
 rail.append([float(F[int(h*.85):int(h*.92),int(w*.17):int(w*.34),0].mean()),
              float(F[int(h*.85):int(h*.92),int(w*.63):int(w*.80),0].mean())])
 write(210+i,v,ease((240-i)/18))
if a.proof:
 assert sorted(x.name for x in out.glob('*.png'))==['0020.png','0150.png','0330.png']
 sys.exit(0)
credits=selected(450,30,None)
if credits:end=type_card(end=True)
for i in credits:write(450+i,end,ease((i+1)/8))
if a.span:sys.exit(0)
assert len(list(out.glob('*.png')))==480
p=np.asarray(rail)
(root/'film_report.json').write_text(json.dumps({'fps':24,'frames':480,'externalFrames':168,'cabinFrames':240,'frameSize':[w,h],'fixedCameraLightingKeys':keys,'railBlueAtFrames':[[int(i),*p[i].tolist()] for i in (0,60,120,180,239)],'note':'Linear interpolation of native-resolution cabin foreground only. Every backdrop image was ray-traced. Exterior ship animation is shot-local staging, not a retarded worldline solution.'},indent=2))
