"""Compare the last twelve driven frames and check all output volumes."""
import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates


def measure(source, run):
    metrics = np.genfromtxt(run/'results/metrics.csv',delimiter=',',names=True)
    if len(metrics)!=72 or not np.allclose(metrics['time'],np.arange(1,73)/24):
        raise ValueError('Expected 72 frames at 24 fps')
    speeds, centres = [], []
    with np.load(source/'source.npz') as data:
        points, weights, tangent = (data[k] for k in ('points','weights','tangent'))
    for i in range(72):
        with np.load(run/'results/fields'/f'{i:04}.npz') as data:
            for key in ('fuel','heat','emission','u','v','w'):
                a = data[key]
                if not np.isfinite(a).all() or (key in ('fuel','heat','emission') and a.min()<0):
                    raise ValueError((i,key))
            if not 45<=i<57:
                continue
            h = float(data['h'])
            grid = points[i+1]/h-.5
            velocity = np.stack([map_coordinates(data[key],(grid+.5*np.eye(3)[j]).T,order=1)
                                 for j,key in enumerate('uvw')],axis=1)
            speeds.append(weights[i+1] @ (velocity*tangent[i+1]).sum(1))
            mass = data['emission'].sum((1,2))
            centres.append(h*(mass@(np.arange(len(mass))+.5))/mass.sum())
    print(run.name,'supply',metrics['supply'].sum(),'div',metrics['div_after'].max(),
          'tangential velocity',np.mean(speeds),'emission x',np.mean(centres),
          'emission z',metrics['height'][45:57].mean(),'end z',metrics['height'][-1],
          'remaining',metrics['emission'][-1]/metrics['emission'][56])


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('runs',type=Path,nargs='+')
    args = parser.parse_args()
    for run in args.runs:
        measure(args.source,run)
