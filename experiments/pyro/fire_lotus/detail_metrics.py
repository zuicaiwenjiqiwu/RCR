"""Validate archived frames and measure the fully open, still-fed interval."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree


def near_surface(points, n, h, width=.05):
    # The surface is static throughout this measurement window.
    bounds = [np.arange(max(0,int((p.min()-width)/h)-1),
                        min(n,int((p.max()+width)/h)+2)) for p in points.T]
    coords = np.stack(np.meshgrid(*bounds,indexing='ij'),axis=-1).reshape(-1,3)
    distance,_ = cKDTree(points).query((coords+.5)*h,distance_upper_bound=width)
    return tuple(coords[np.isfinite(distance)].T)


def rotational_rate(flow,h,light):
    centred = []
    for axis,face in enumerate(flow):
        v = np.moveaxis(face,axis,0)
        centred.append(np.moveaxis((v[1:]+v[:-1])*.5,0,axis))
    squared = np.zeros_like(light)
    for i,j in ((1,2),(2,0),(0,1)):
        squared += (np.gradient(centred[j],h,axis=i)-np.gradient(centred[i],h,axis=j))**2
    return (np.sqrt(squared)*light).sum()/light.sum()


def summarize(run,source):
    metrics = np.genfromtxt(run/'results/metrics.csv',names=True,delimiter=',')
    meta = json.loads((run/'run.json').read_text(encoding='utf8'))
    if (meta['status']!='succeeded' or len(metrics)!=72
            or not np.allclose(metrics['time'],np.arange(1,73)/24)
            or not np.isclose(metrics['supply'].sum(),.665)):
        raise ValueError(f'Unexpected run: {run}')
    points,weights,tangents = source
    history = []
    for frame in range(72):
        with np.load(run/'results'/'fields'/f'{frame:04}.npz') as data:
            h = float(data['h'])
            light = data['emission']
            flow = [data[k] for k in 'uvw']
            if (not np.isclose(data['time'],(frame+1)/24) or
                    not all(np.isfinite(a).all() for a in flow) or
                    not all(np.isfinite(a).all() and a.min()>=0 for a in (data['fuel'],data['heat'],light))):
                raise ValueError((run,frame))
            if frame==45:
                mask = near_surface(points,len(light),h)
            if 45<=frame<57:
                vel = np.stack([map_coordinates(a,(points/h-.5+.5*np.eye(3)[j]).T,
                                                 order=1) for j,a in enumerate(flow)],axis=1)
                tangent = weights @ (vel*tangents).sum(1)
                history.append([tangent,light[mask].sum()/light.sum(),rotational_rate(flow,h,light)])
    speed,share,rotation = np.mean(history,axis=0)
    return dict(run=run.name,n=len(light),seconds=meta['elapsed_s'],substeps=int(metrics['steps'].sum()),
                max_steps=int(metrics['steps'].max()),max_div=float(metrics['div_after'].max()),
                peak_speed=float(metrics['vmax'].max()),tangent=float(speed),near=float(share),
                rotation=float(rotation),height=float(metrics['height'][45:57].mean()),
                remaining=float(metrics['emission'][-1]/metrics['emission'][56]))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('runs',nargs='+',type=Path)
    args = parser.parse_args()
    with np.load(args.source) as data:
        source = []
        for k in ('points','weights','tangent'):
            a = data[k][46:58]
            if not np.allclose(a,a[0]):
                raise ValueError('Expected static, fully open source')
            source.append(a[0])
    print(json.dumps([summarize(run,source) for run in args.runs],indent=2))
