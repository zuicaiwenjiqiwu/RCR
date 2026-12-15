import json,sys
from pathlib import Path
import cv2,numpy as np
S=Path(sys.argv[1]); first,last=map(int,sys.argv[2:])
frames=np.arange(first,last+1)
def pic(root,name):
 a=cv2.imread(str(root/name),cv2.IMREAD_UNCHANGED)
 if a is None or not np.isfinite(a).all(): raise RuntimeError(str(root/name))
 return a
def Y(A):return A[:,:,:3] @ np.array([.0722,.7152,.2126],dtype=np.float32)
area=[];cent=[];arc=[];profiles=[];rail=[];err=0;disk=0;frame_size=None
for t in frames:
 p=S/f'{t:04}'
 m=json.loads((p/'plates.json').read_text())
 s=m['planes'][0]
 err+=s['backgroundStats']['error']+s['skyStats']['error'];disk+=s['backgroundStats']['disk']+s['skyStats']['disk']
 A=pic(p,'bg0.exr');F=pic(p,'fg0.exr');C=pic(p,'combined.exr')
 expected=F[:,:,:3]+A*(1-F[:,:,3:4].clip(0,1))
 assert np.max(np.abs(expected*2**s['ev']-C))<1e-6
 assert len(m['planes'])==1 and A.shape==C.shape and F.shape[:2]==A.shape[:2]
 h,w=A.shape[:2];frame_size=(w,h)
 b=Y(A)
 _,lab,stat,xy=cv2.connectedComponentsWithStats((b<5e-8).astype('uint8'))
 k=max(range(1,len(stat)),key=lambda k:stat[k,4])
 cx,cy=xy[k]; rr=(stat[k,4]/np.pi)**.5
 assert .20*w<cx<.8*w and .2*h<cy<.8*h and rr>h*.11
 cent.append((float(cx),float(cy)));area.append(float(stat[k,4]))
 t=np.linspace(-np.pi,np.pi,360,endpoint=False)[None,:]
 r=np.linspace(1.0,1.62,60)[:,None]*rr
 gridx=(cx+r*np.cos(t)).astype(np.float32);gridy=(cy+r*np.sin(t)).astype(np.float32)
 v=cv2.remap(b,gridx,gridy,cv2.INTER_LINEAR)
 prof=np.max(v,axis=0)
 arc.append(float(np.mean(v)))
 profiles.append(prof)
 yy,xx=np.indices((h,w)); il=F[:,:,3]>.995
 a=(yy>.86*h)&(yy<.94*h)&(xx>.11*w)&(xx<.37*w)&il
 z=(yy>.86*h)&(yy<.94*h)&(xx>.56*w)&(xx<.82*w)&il
 rail.append([float(F[:,:,0][a].mean()),float(F[:,:,0][z].mean())])
assert err==disk==0
def jumps(x):
 x=np.asarray(x); delta=np.abs(np.diff(x))
 return dict(min=float(x.min()),max=float(x.max()),adjP95=float(np.quantile(delta,.95)),adjMax=float(delta.max()),
            maxAbsSecond=float(np.abs(np.diff(x,n=2)).max()))
p=np.array(cent)
data=dict(frameRange=[first,last],frames=len(frames),width=frame_size[0],height=frame_size[1],unresolved=err,
          diskHits=disk,arcRadialMean=jumps(arc),maxShadowCenterStepPx=float(np.linalg.norm(np.diff(p,axis=0),axis=1).max()),
          shadowCenterSpanPx=list(map(float,np.ptp(p,axis=0))),railLeft=jumps(np.array(rail)[:,0]),
          railRight=jumps(np.array(rail)[:,1]))
(S/'temporal_check.json').write_text(json.dumps(data,indent=2))
print(json.dumps(data,indent=2))
