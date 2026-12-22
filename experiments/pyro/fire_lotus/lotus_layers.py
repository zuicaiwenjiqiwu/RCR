"""Four concentric rings, indexed from the heart outward."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import lotus_shape as shape
from .nine import heart, RATE, ease
from .triplet import quadrature

COUNTS = (3, 6, 9, 12)
RADII = (.323, .441, .558, .678)
DURATION = 2.2
LAG = DURATION*(shape.INNER_START-shape.OUTER_START)/(shape.OUTER_END-shape.OUTER_START)
STARTS = tuple(.45+(3-k)*LAG for k in range(4))


def phase(t,k):
    return ease(t, STARTS[k], STARTS[k]+DURATION)


def ring(t,k,u=shape.U,v=shape.V,*,spiral=False,spiral_scale=1.):
    """Nest the buds and stagger the tips. Narrow the two added rings tangentially."""
    count = COUNTS[k]
    a = phase(t,k)
    ids = np.arange(count)[:,None,None]
    p = shape.surface(a,k==0,ids,np.broadcast_to(u,(count,*u.shape)),v)
    x,y,z = p.transpose(3,0,1,2)
    phi = (np.pi/2 if k==0 else np.pi/3)+ids*2*np.pi/(3 if k==0 else 6)
    az = (np.pi/2,np.pi/3,np.pi/2,np.pi/12)[k]+ids*2*np.pi/count
    theta = az + (6/count if k>1 else 1)*np.arctan2(y*np.cos(phi)-x*np.sin(phi),
                                                        x*np.cos(phi)+y*np.sin(phi))
    scale = RADII[k]/(.957 if k==0 else 1.308)
    r = np.hypot(x,y)*scale
    if spiral:
        # A fixed radial shear, not a time-dependent spin of the flower.
        theta = theta-az+np.deg2rad(90+3*k+47*(r/RADII[-1])**1.35)+ids*2*np.pi/count
        if spiral_scale != 1.:
            # Rotate each transverse section rigidly by the change in its
            # centreline angle. This includes the original small tip offset.
            uc = np.broadcast_to(u[:,:1],(count,len(u),1))
            mid = shape.surface(a,k==0,ids,uc,0.)
            mx,my = mid[...,0],mid[...,1]
            delta = min(1.,6/count)*np.arctan2(my*np.cos(phi)-mx*np.sin(phi),
                                                mx*np.cos(phi)+my*np.sin(phi))
            radius = np.hypot(mx,my)*scale
            offset = delta+np.deg2rad(3*k+47*(radius/RADII[-1])**1.35)
            theta += (spiral_scale-1.)*offset
    h = (.153,.152,.109,.066)[k]+z*(.365,.382,.329,.265)[k]
    h += (1-a)*u*(.045,.015,.09,.161)[k]
    return np.stack([.8+r*np.cos(theta),.8+r*np.sin(theta),h],axis=-1)


def rates(t):
    amounts = [.042,.082,.122,.164]
    return [.008]+[q*ease(t,max(0.,s-.55),s+.04)*(.36+.64*phase(t,k))
                   for k,(s,q) in enumerate(zip(STARTS,amounts))]


def generate(folder,spiral=False,spiral_scale=1.):
    folder.mkdir(parents=True,exist_ok=False)
    times = np.arange(shape.FRAMES+1)/shape.FPS
    u,v = np.meshgrid(np.linspace(0,1,33),np.linspace(-1,1,21),indexing='ij')
    hub = heart()
    frames = []
    for t in times:
        parts = [hub]+[quadrature(ring(t,k,u,v,spiral=spiral,spiral_scale=spiral_scale),swirl)
                       for k,swirl in enumerate((.38,.24,.19,.15))]
        pts,w,d = (np.concatenate(a) for a in zip(*parts))
        frames.append((pts,w/len(parts),d))
    pts,w,d = map(np.stack,zip(*frames))
    ends = np.cumsum([len(p) for p,_,_ in parts])
    if pts.min()<=.025 or pts.max()>=1.575:
        raise ValueError('Source outside deposition support')
    supply = np.array([rates(t) for t in times])
    np.savez(folder/'source.npz',times=times,points=pts,weights=w,tangent=d,
             group_ends=ends,group_gain=supply/RATE,spiral=spiral,spiral_scale=spiral_scale)
    params = dict(source='source.npz',resolution=64,frames=shape.FRAMES,fps=shape.FPS,
                  substeps=8,jet=.76,cutoff=times[-1],rate=RATE,advection='maccormack',
                  confinement=6.,guidance=4.,cfl=.85)
    task = dict(schema='rcr.task/1',engine='pyro',task='simulate',parameters=params)
    (folder/'lotus.json').write_text(json.dumps(task,indent=2),encoding='utf8')
    np.savetxt(folder/'supply.csv',np.column_stack([times,supply]),delimiter=',',
               header='time,core,three,six,nine,twelve',comments='')
    print(STARTS,ends,pts.min((0,1)),pts.max((0,1)))


def parse_options(parser):
    parser.add_argument('--spiral',action='store_true')
    parser.add_argument('--spiral-scale',type=float,default=1.)
    args = parser.parse_args()
    if not 0 <= args.spiral_scale <= 1 or (args.spiral_scale != 1 and not args.spiral):
        parser.error('Use --spiral with a scale from 0 to 1')
    return args


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    args = parse_options(parser)
    generate(args.folder,args.spiral,args.spiral_scale)
