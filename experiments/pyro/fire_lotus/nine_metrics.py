"""Raw emission and metered source checks, independent of camera and grading."""
import argparse
import json
from pathlib import Path

import numpy as np

from engines.pyro.physics import SIZE
from .nine import FPS, FRAMES, RATE


def sectors(light,x,y):
    radius = np.hypot(x,y)
    theta = np.arctan2(y,x)
    annulus = (radius>=.46)&(radius<.62)
    cols = light.sum(2)
    # Six axes at multiples of 60 degrees. Halfway sectors are the gaps.
    score = np.cos(6*theta)
    threshold = np.cos(np.pi/4)
    tips = cols[annulus & (score>threshold)].mean()
    gaps = cols[annulus & (score<-threshold)].mean()
    return gaps/tips if tips>0 else np.nan


def inspect(run):
    meta = json.loads((run/'run.json').read_text(encoding='utf8'))
    argv = meta['command']
    source = Path(argv[argv.index('--source')+1])
    rows = np.genfromtxt(run/'results/metrics.csv',names=True,delimiter=',')
    if (meta['status']!='succeeded' or len(rows)!=FRAMES
            or not np.allclose(rows['time'],np.arange(1,FRAMES+1)/FPS)):
        raise ValueError('Expected 96 frames at 24 fps')
    with np.load(source) as data:
        rates = data['group_gain']*RATE
        supply = .5*(rates[1:]+rates[:-1])/FPS
        supply[90:] = 0
    np.testing.assert_allclose(rows['supply'],supply.sum(1),rtol=0.,atol=1.e-12)
    core,ratio,top = [],[],[]
    for i in range(FRAMES):
        with np.load(run/'results'/'fields'/f'{i:04}.npz') as data:
            light = data['emission']
            n = len(light)
            h = SIZE/n
            if not np.isclose(data['time'],(i+1)/FPS) or not np.isclose(data['h'],h):
                raise ValueError('Frame metadata mismatch')
            for k in ('fuel','heat','emission','u','v','w'):
                a = light if k=='emission' else data[k]
                if not np.isfinite(a).all() or (k in ('fuel','heat','emission') and a.min()<0):
                    raise FloatingPointError((run,i,k))
            z = (np.arange(n)+.5)*h
            x,y = np.meshgrid(z-SIZE/2,z-SIZE/2,indexing='ij')
            if 68<=i<90:
                region = light[np.hypot(x,y)<.08][:,(z>=.2)&(z<.45)]
                core.append(region.sum()*h**3)
                ratio.append(sectors(light,x,y))
            top.append(light[:,:,z>=SIZE-.05].sum()/max(light.sum(),1.e-30))
    return dict(run=run.name,n=n,elapsed=meta['elapsed_s'],supply=supply.sum(0).tolist(),
                actual=float(rows['supply'].sum()),steps=int(rows['steps'].sum()),
                divergence=float(rows['div_after'].max()),peak_top=float(max(top)),
                core_emission=float(np.mean(core)),gap_ratio=float(np.mean(ratio)),
                residue=float(rows['emission'][-1]/rows['emission'][89]))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('runs',type=Path,nargs='+')
    args = parser.parse_args()
    print(json.dumps([inspect(p) for p in args.runs],indent=2))
