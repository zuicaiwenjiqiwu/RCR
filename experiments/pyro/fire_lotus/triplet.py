"""Three curved emitters sharing a single moving-source archive and MAC domain."""
import argparse
import json
from pathlib import Path

import numpy as np

from engines.pyro.physics import SIZE


def blossom(time, nu=96, nv=60):
    u,v = np.meshgrid(np.linspace(0,1,nu+1),np.linspace(-1,1,nv+1),indexing='ij')
    s = np.clip((time-.22)/1.5,0.,1.)
    opening = s*s*(3.-2.*s)
    shape = np.maximum(0.,np.sin(np.pi*u))**.78
    r = .035+(.145+.395*opening)*u+.062*shape
    width = (.114+.082*opening)*shape
    z = .135+.58*u-.39*opening*u**1.65+.105*opening*u**7+.105*v*v*shape
    theta = np.pi/2+np.arange(3)[:,None,None]*(2*np.pi/3)+.20*(1-opening)*u
    x = SIZE/2+r*np.cos(theta)-width*v*np.sin(theta)
    y = SIZE/2+r*np.sin(theta)+width*v*np.cos(theta)
    return np.stack([x,y,np.broadcast_to(z,x.shape)],axis=-1)


def quadrature(mesh,swirl):
    du = np.diff(mesh,axis=1)
    dv = np.diff(mesh,axis=2)
    du = .5*(du[:,:,1:]+du[:,:,:-1])
    dv = .5*(dv[:,1:]+dv[:,:-1])
    area = np.linalg.norm(np.cross(du,dv),axis=-1)
    p = .25*(mesh[:,1:,1:]+mesh[:,:-1,1:]+mesh[:,1:,:-1]+mesh[:,:-1,:-1])
    direction = du/np.linalg.norm(du,axis=-1,keepdims=True)
    # Prescribe an azimuthal bias close to the roots only, common handedness.
    x,y = p[...,0]-SIZE/2,p[...,1]-SIZE/2
    radial = np.hypot(x,y)
    azimuth = np.stack([-y,x,np.zeros_like(x)],axis=-1)/radial[...,None]
    direction += swirl*np.exp(-(radial[...,None]/.145)**2)*azimuth
    direction /= np.linalg.norm(direction,axis=-1,keepdims=True)
    return p.reshape(-1,3),area.ravel()/area.sum(),direction.reshape(-1,3)


def generate(folder,swirl=.55):
    folder.mkdir(parents=True,exist_ok=False)
    times = np.arange(73)/24
    frames = [quadrature(blossom(t),swirl) for t in times]
    points,weights,tangent = map(np.stack,zip(*frames))
    if not (np.all(points>SIZE/128) and np.all(points<SIZE-SIZE/128)):
        raise ValueError('Surface outside the deposition support')
    np.savez(folder/'source.npz',times=times,points=points,weights=weights,tangent=tangent)
    params = dict(source='source.npz',resolution=128,frames=72,fps=24,substeps=10,
                  jet=.79,cutoff=2.625,rate=.206,advection='maccormack',
                  confinement=6.,guidance=4.,cfl=.85)
    config = dict(schema='rcr.task/1',engine='pyro',task='simulate',parameters=params)
    (folder/'triplet.json').write_text(json.dumps(config,indent=2),encoding='utf8')
    info = dict(swirl=swirl,samples_per_petal=points.shape[1]//3,
                minimum=points.min((0,1)).tolist(),maximum=points.max((0,1)).tolist())
    (folder/'geometry.json').write_text(json.dumps(info,indent=2),encoding='utf8')
    print(info)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--swirl',type=float,default=.55)
    args = parser.parse_args()
    generate(args.folder,args.swirl)
