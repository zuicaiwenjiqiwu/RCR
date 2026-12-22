"""Measure separation, root rotation and proximity of the luminous plume to the outlet."""
import argparse
from pathlib import Path
import json

import numpy as np

from engines.pyro.physics import SIZE


def separation(light, x, y):
    """Mean column emission between petals divided by that along the three axes."""
    radius = np.hypot(x,y)
    ring = (radius>=.25) & (radius<.55)
    phase = np.cos(3*(np.arctan2(y,x)-np.pi/2))
    limit = np.cos(np.pi/4)
    cols = light.sum(axis=2)
    axis = cols[ring & (phase>limit)].mean()
    gap = cols[ring & (phase<-limit)].mean()
    return gap/axis if axis>0 else np.nan


def swirl_speed(u,v,x,y,z):
    """Signed volume mean in a fixed annulus about the flower axis."""
    r = np.hypot(x,y)
    ring = (r>=.075) & (r<.125)
    slab = (z>=.15) & (z<.275)
    uc = .5*(u[1:]+u[:-1])
    vc = .5*(v[:,1:]+v[:,:-1])
    vx = uc[ring][:,slab].mean(1)
    vy = vc[ring][:,slab].mean(1)
    return np.mean((x[ring]*vy-y[ring]*vx)/r[ring])


def inspect(run):
    meta = json.loads((run/'run.json').read_text(encoding='utf8'))
    rows = np.genfromtxt(run/'results/metrics.csv',names=True,delimiter=',')
    if meta['status']!='succeeded' or len(rows)!=72 or not np.isclose(rows['supply'].sum(),.206*2.625):
        raise ValueError('Incomplete run or incompatible settings')
    gap,swirl,top = [],[],[]
    for i in range(72):
        with np.load(run/'results'/'fields'/f'{i:04}.npz') as data:
            u,v,w = (data[k] for k in ('u','v','w'))
            light = data['emission']
            n = len(light)
            if not np.isclose(data['h'],SIZE/n) or not np.isclose(data['time'],(i+1)/24):
                raise ValueError('Frame or voxel mismatch')
            if not all(np.isfinite(a).all() for a in (u,v,w)):
                raise FloatingPointError('Invalid velocity')
            for scalar in (light,data['fuel'],data['heat']):
                if not np.isfinite(scalar).all() or scalar.min()<0:
                    raise FloatingPointError('Invalid scalar field')
            z = (np.arange(n)+.5)*SIZE/n
            x,y = np.meshgrid(z-SIZE/2,z-SIZE/2,indexing='ij')
            top.append(light[:,:,z>=SIZE-.05].sum()/light.sum())
            if 41<=i<63:
                gap.append(separation(light,x,y))
                swirl.append(swirl_speed(u,v,x,y,z))
    return dict(run=run.name,n=n,seconds=meta['elapsed_s'],steps=int(rows['steps'].sum()),
                max_div=float(rows['div_after'].max()),supply=float(rows['supply'].sum()),
                gap_ratio=float(np.mean(gap)),root_speed=float(np.mean(swirl)),
                positive_frames=int(np.count_nonzero(np.array(swirl)>0)),
                peak_top_fraction=float(max(top)),outlet_frame=int(np.argmax(top)+1),
                final_light_ratio=float(rows['emission'][-1]/rows['emission'][62]))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('runs',type=Path,nargs='+')
    args = parser.parse_args()
    print(json.dumps([inspect(run) for run in args.runs],indent=2))
