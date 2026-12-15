"""Native UHD-independent 1080p sampler for the original single cold-blue sky."""
import argparse, hashlib, json, math, multiprocessing as mp, time
from pathlib import Path
import numpy as np
from PIL import Image
from .cold import ROOT, shoot, present, skyfield, footprint_flags

W,H,FPS,FRAMES=1920,1080,24,600
ANCHORS={0:[3,0,0,0,1.5,104],
         432:[-1.65,.023225013660271798,.22157327421593287,-3,3,101]}

def pose(row):
    if isinstance(row, (list,tuple)):
        p=list(map(float,row))
    else:
        b=row['beta']
        if not isinstance(b,(list,tuple)) or len(b)!=3 or abs(b[0]+.1)>1e-8 or abs(b[2])>1e-8:
            raise ValueError('Expected L3 local beta=[-0.10,beta_phi,0]')
        if not math.isclose(row.get('spin',.12),.12,abs_tol=1e-10):
            raise ValueError('Wrong wormhole spin for the L3 edit')
        p=[float(v) for v in (row['l'],b[1],row['phi'],row['yaw'],row['pitch'],row['hfov'])]
    if len(p)!=6 or not np.isfinite(p).all() or p[1]**2+.01>=1 or not 0<p[5]<175:
        raise ValueError('Invalid L3 pose')
    return p

def load(path,preview=False):
    data=json.loads(path.read_text())
    rows=data.get('poses',data.get('frames',data.get('states'))) if isinstance(data,dict) else data
    if isinstance(rows,list):
        rows={int(v.get('frame',i) if isinstance(v,dict) else i):v for i,v in enumerate(rows)}
    else:
        rows={int(k):v for k,v in rows.items()}
    pp={f:pose(v) for f,v in rows.items()}
    if any(f not in pp or not np.allclose(pp[f],a,atol=1e-5,rtol=0) for f,a in ANCHORS.items()):
        raise ValueError('Not the known cold-blue edition: frame 0 or frame 432 does not match')
    if not preview:
        if set(pp)!=set(range(FRAMES)) or abs(pp[336][0])>1e-6 or any(pp[i][0]>=pp[i-1][0] for i in range(1,FRAMES)):
            raise ValueError('Expected 600 original L3 poses and continuous crossing at frame 336')
    return pp

def stripe(job):
    start, pp, w,h = job
    top=max(0,start-1)
    y,x=np.mgrid[top:min(h,start+49),:w]
    mid=slice(start-top,start-top+min(48,h-start))
    samples=0
    def render(xp,yp):
        nonlocal samples
        a,r=shoot(w,h,xp,yp,pp,sigma=.0013)
        samples+=r.status.size
        if r.status.any():
            # At a point on the critical curve, sample an infinitesimally
            # displaced direction. Never substitute rays from a different sky.
            bad=r.status!=0
            b,s=shoot(w,h,xp[bad]+.025,yp[bad]-.035,pp,sigma=.0013)
            samples+=s.status.size
            if s.status.any():
                raise ValueError(f'Unresolved noncritical rays in rows {start}:{start+48}')
            a[bad]=b
            r.direction[bad]=s.direction
            r.universe[bad]=s.universe
        return a,r
    rgb,r=render(x+.5,y+.5)
    mask=footprint_flags(r.direction,r.universe,math.radians(2.15))[mid]
    rgb=rgb[mid].copy()
    if mask.any():
        px,py=x[mid][mask],y[mid][mask]
        for dx,dy in ((.25,.25),(.75,.25),(.25,.75),(.75,.75)):
            a,_=render(px+dx,py+dy)
            rgb[mask]+=a
        rgb[mask]/=5.
    return start,rgb,int(samples),int(mask.sum())

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--poses',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--end',type=int,default=600)
    p.add_argument('--benchmark',action='store_true')
    p.add_argument('--validate-only',action='store_true')
    a=p.parse_args()
    if not 0 <= a.start < a.end <= FRAMES: p.error("invalid frame range")
    pp=load(a.poses,a.benchmark)
    if a.validate_only:
        print('Validated frame list and known anchor poses.');return
    a.out.mkdir(exist_ok=True,parents=True)
    digest=hashlib.sha256(a.poses.read_bytes())
    sources = [Path(__file__).resolve(), Path(__file__).with_name('cold.py'),
               Path(__file__).parents[1]/'configs'/'star-selection.json',
               *(ROOT/'engines/wormhole').rglob('*.py')]
    for path in sorted(sources):
        digest.update(path.read_bytes())
    fingerprint=digest.hexdigest()
    key=a.out/'source.sha256'
    try:
        with key.open('x') as fp: fp.write(fingerprint+'\n')
    except FileExistsError:
        for _ in range(10):
            if key.stat().st_size>0: break
            time.sleep(.2)
        if key.read_text().strip()!=fingerprint:
            raise SystemExit('Refusing to mix a previous render with a different source')
    ids=(0,432) if a.benchmark else range(a.start,a.end)
    skyfield()
    with mp.get_context('fork' if 'fork' in mp.get_all_start_methods() else 'spawn').Pool(a.workers) as pool:
        for f in ids:
            path=a.out/f'{f:04d}.png'; stats=path.with_suffix('.json')
            if stats.exists() and path.exists():
                try:
                    record=json.loads(stats.read_text())
                    if record['id']==fingerprint and record['frame']==f:
                        with Image.open(path) as img:
                            if img.size==(W,H):
                                img.verify()
                                print('reuse',f,flush=True);continue
                except (OSError,ValueError,KeyError):
                    pass
            start=time.monotonic()
            pic=np.empty((H,W,3),dtype='f'); n=aa=0
            for top,r,m,k in pool.imap_unordered(stripe,[(i,pp[f],W,H) for i in range(0,H,48)]):
                pic[top:top+len(r)]=r
                n+=m; aa+=k
            hdr=present(pic,glare=False)
            tmp=path.with_suffix('.tmp')
            Image.fromarray(hdr).save(tmp,format='PNG',compress_level=2)
            tmp.replace(path)
            out=dict(id=fingerprint,frame=f,width=W,height=H,rays=n,adaptive=aa,unresolved=0,elapsed_s=time.monotonic()-start)
            tmp=stats.with_suffix('.json.tmp')
            tmp.write_text(json.dumps(out)+'\n');tmp.replace(stats)
            print(json.dumps(out),flush=True)

if __name__=='__main__':
    main()
