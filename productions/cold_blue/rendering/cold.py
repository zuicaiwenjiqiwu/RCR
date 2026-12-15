from functools import lru_cache
from pathlib import Path
import json
import numpy as np
from engines.wormhole.physics import trace
from engines.wormhole.optics import present
from engines.wormhole.rendering.camera import View
from engines.wormhole.rendering.sampling import footprint_flags
from engines.wormhole.sky import Sky, bake_nebula

ROOT = Path(__file__).resolve().parents[3]
SELECTION = Path(__file__).parents[1]/"configs" / "star-selection.json"

@lru_cache(1)
def skyfield():
    sky = Sky(seed=42, selection=json.loads(SELECTION.read_text()))
    bake_nebula(42,-1)
    return sky

def shoot(w,h,x,y,pose, *, stars=True, tol=2e-7, sigma=.0026):
    l,bp,phi,yaw,pitch,hfov=pose
    a,b=np.radians([yaw,pitch])
    view=View((-np.cos(a)*np.cos(b),np.sin(a)*np.cos(b),np.sin(b)),hfov)
    r=trace(view.rays(x,y,w,h), l=l,beta=[-.1,bp,0.],spin=.12,tol=tol)
    c,s=np.cos(phi),np.sin(phi)
    rot=np.array([[c,s,0],[-s,c,0],[0,0,1]])
    d=r.direction.reshape(-1,3)@rot
    u=r.universe.ravel()
    sky=skyfield()
    im=np.zeros_like(d,dtype=np.float32)
    for k in (1,-1):
        a=u==k
        if a.any():
            im[a]=sky.sample(d[a],k,stars=stars,nebula=k==-1,star_sigma=sigma)
    return im.reshape(r.direction.shape),r

if __name__=='__main__':
    from PIL import Image
    y,x=np.mgrid[:270,:480]
    ref=np.memmap(ROOT/'runtime/ref.rgb',np.uint8,'r',shape=(600,270,480,3))
    for f,pose in [(0,(3.,0,0,0,1.5,104)),(432,(-1.65,.023225013660271798,.22157327421593287,-3,3,101))]:
        rgb,r=shoot(480,270,x+.5,y+.5,pose)
        pic=present(rgb,glare=False)
        print(f, np.mean(abs(pic.astype('f')-ref[f])), np.percentile(pic,(50,90,99)),np.percentile(ref[f],(50,90,99)),np.mean(r.universe==-1), flush=True)
        Image.fromarray(np.vstack((ref[f],pic))).save(ROOT/'output'/f'cmp-{f}.png')
