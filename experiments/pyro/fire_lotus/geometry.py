"""Generate the animated surface and the exact particle input shared by both runs."""
import argparse
from pathlib import Path
import json
import numpy as np

from engines.pyro.physics import SIZE, deposit


def surface(u, v, time):
    s = np.clip((time-.25)/1.65, 0, 1)
    a = s*s*(3-2*s)
    width = np.maximum(0, np.sin(np.pi*u))**.72
    x = .28 + (.19+.78*a)*u + .07*np.sin(np.pi*u)
    y = .8 + (.23+.13*a)*width*v
    z = .16 + .97*u - .64*a*u**1.65 + .16*width*v*v + .07*a*u**8
    return np.stack(np.broadcast_arrays(x,y,z), axis=-1)


def generate(dest, n=64):
    dest.mkdir(parents=True, exist_ok=False)
    u, v = np.meshgrid(np.linspace(0,1,65), np.linspace(-1,1,41), indexing="ij")
    times = np.arange(73)/24
    mesh = np.array([surface(u,v,t) for t in times])
    du = np.diff(mesh, axis=1)
    dv = np.diff(mesh, axis=2)
    du = .5*(du[:,:,1:]+du[:,:,:-1])
    dv = .5*(dv[:,1:]+dv[:,:-1])
    area = np.linalg.norm(np.cross(du,dv), axis=-1).reshape(len(times),-1)
    tangent = (du/np.linalg.norm(du,axis=-1,keepdims=True)).reshape(len(times),-1,3)
    points = ((mesh[:,1:,1:]+mesh[:,1:,:-1]+mesh[:,:-1,1:]+mesh[:,:-1,:-1])/4).reshape(len(times),-1,3)
    weights = area/area.sum(axis=1,keepdims=True)
    np.savez(dest/'source.npz', times=times, points=points, weights=weights, tangent=tangent)
    slices, checks = [], []
    centres = (np.arange(n)+.5)*SIZE/n
    for t, p, w, m, ar in zip(times,points,weights,mesh,area):
        grid = deposit(p,w,n)
        centroid = np.array([centres @ np.moveaxis(grid,i,0).sum((1,2)) for i in range(3)])
        checks.append([t,*m[-1,20],ar.sum(),1-grid.sum(),np.linalg.norm(centroid-w@p)])
        slices.append(grid[:,n//2-1:n//2+1].sum(1))
    np.savez(dest/'geometry.npz', mesh=mesh, times=times, slices=slices)
    np.savetxt(dest/'geometry.csv',checks,delimiter=',',header='t,tip_x,tip_y,tip_z,area,loss,centroid_error',comments='')
    for name, jet in [('control',0.),('jet',1.25)]:
        task = dict(schema='rcr.task/1',engine='pyro',task='simulate',
                    parameters=dict(source='source.npz',resolution=n,jet=jet))
        (dest/f'{name}.json').write_text(json.dumps(task,indent=2),encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    generate(parser.parse_args().folder)
