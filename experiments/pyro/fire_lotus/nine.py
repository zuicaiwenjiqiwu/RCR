"""Two rings of petals and a separately metered central burner."""
import argparse
import json
from pathlib import Path

import numpy as np

from engines.pyro.physics import SIZE
from .triplet import quadrature

FPS = 24
FRAMES = 96
RATE = .36


def ease(t, start, end):
    x = np.clip((t-start)/(end-start),0.,1.)
    return x*x*(3.-2.*x)


def layer(t,inner):
    count,nu,nv = (3,56,32) if inner else (6,84,46)
    u,v = np.meshgrid(np.linspace(0,1,nu+1),np.linspace(-1,1,nv+1),indexing='ij')
    b = np.sin(np.pi*u)**.78
    if inner:
        a = ease(t,.25,1.375)
        r = .052+(.073+.221*a)*u+.034*b
        width = (.076+.039*a)*b
        z = .207+.412*u-.202*a*u**1.65+.077*a*u**7+.068*v*v*b
        offset = np.pi/2
    else:
        a = ease(t,1.5,2.875)
        r = .114+(.153+.377*a)*u+.058*b
        width = (.094+.061*a)*b
        z = .125+.47*u-.369*a*u**1.65+.10*a*u**7+.083*v*v*b
        offset = np.pi/2+np.pi/6
    angle = offset+np.arange(count)[:,None,None]*(2*np.pi/count)+.14*(1.-a)*u
    x = SIZE/2+r*np.cos(angle)-width*v*np.sin(angle)
    y = SIZE/2+r*np.sin(angle)+width*v*np.cos(angle)
    return np.stack((x,y,np.broadcast_to(z,x.shape)),axis=-1)


def heart():
    # Equal projected area spiral sampling of a shallow dome.
    k = np.arange(512)+.5
    r = .076*np.sqrt(k/len(k))
    angle = np.pi*(3.-np.sqrt(5.))*k
    x,y = r*np.cos(angle),r*np.sin(angle)
    p = np.stack((SIZE/2+x,SIZE/2+y,.218+.036*(1.-(r/.076)**2)),axis=1)
    d = np.stack((-y/.085,x/.085,np.ones_like(r)),axis=1)
    return p,np.full(len(k),1./len(k)),d/np.linalg.norm(d,axis=1,keepdims=True)


def rates(t,core):
    return np.array([core, .081*ease(t,.08333333333333333,.375),
                     .272*ease(t,1.375,1.875)])


def generate(folder,core=.010):
    write_sources(folder,core,layer,rates,FRAMES,128,3.75)


def write_sources(folder,core,geometry,supply,frame_count,resolution,cutoff):
    if not np.isfinite(core) or core<0:
        raise ValueError('Invalid central supply')
    folder.mkdir(parents=True,exist_ok=False)
    times = np.arange(frame_count+1)/FPS
    hub = heart()
    frames = []
    for t in times:
        parts = (hub,quadrature(geometry(t,True),.38),quadrature(geometry(t,False),.24))
        points,weights,direction = (np.concatenate(items) for items in zip(*parts))
        frames.append((points,weights/len(parts),direction))
    ends = np.cumsum([len(p) for p,_,_ in parts])
    points,weights,tangent = map(np.stack,zip(*frames))
    if not (np.all(points>SIZE/64) and np.all(points<SIZE-SIZE/64)):
        raise ValueError('Source too close to the domain wall')
    gains = np.array([supply(t,core)/RATE for t in times])
    np.savez(folder/'source.npz',times=times,points=points,weights=weights,tangent=tangent,
             group_ends=ends,group_gain=gains)
    params = dict(source='source.npz',resolution=resolution,frames=frame_count,fps=FPS,substeps=10,
                  jet=.76,cutoff=cutoff,rate=RATE,advection='maccormack',
                  confinement=6.,guidance=4.,cfl=.85)
    task = dict(schema='rcr.task/1',engine='pyro',task='simulate',parameters=params)
    (folder/'nine.json').write_text(json.dumps(task,indent=2),encoding='utf8')
    np.savetxt(folder/'supply.csv',np.column_stack((times,gains*RATE)),delimiter=',',
               header='time,core,inner,outer',comments='')
    print('Groups:',np.diff(np.r_[0,ends]),'Domain:',points.min((0,1)),points.max((0,1)))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--core',type=float,default=.010)
    args = parser.parse_args()
    generate(args.folder,args.core)
