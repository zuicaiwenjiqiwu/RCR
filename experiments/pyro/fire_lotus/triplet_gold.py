"""Optional emissive petal veins. No contribution to the simulated fields."""
import argparse
import json
from pathlib import Path
import shutil
import time

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from engines.pyro.physics import SIZE, deposit
from .detail_render import integrate, encode
from .triplet import blossom
from .triplet_render import camera, fields
from .render import write


def filaments(t,n):
    """Sample the two margins and moving fine veins, weighted per unit length."""
    h = SIZE/n
    mesh = blossom(t,nu=192,nv=100)
    u = (np.arange(192)+.5)/192
    pts,weights = [],[]
    for idx in (0,13,28,50,72,87,100):
        line = mesh[:,:,idx]
        p = .5*(line[:,1:]+line[:,:-1])
        ds = np.linalg.norm(np.diff(line,axis=1),axis=-1)
        strength = 1. if idx in (0,100) else .22 if idx==50 else .085
        pulse = .13+.87*np.cos(9*u-6*t+idx*.35)**2
        ripple = .55+.45*np.sin(37*p[...,0]+25*p[...,1]-15*t)
        pts.append(p.reshape(-1,3))
        weights.append((strength*ds*pulse*ripple).ravel())
    field = deposit(np.concatenate(pts),np.concatenate(weights),n)
    glow = gaussian_filter(field, .008/h, mode='constant')*(.0042/h**3)
    # A glowing hub centred on the three roots, with a narrow axial core.
    x = (np.arange(n)+.5)*h-.8
    radius2 = x[:,None]**2+x[None,:]**2
    kernel = np.exp(-radius2/(2*.024**2))[:,:,None]
    glow += (5.+1.5*np.sin(16*t))*kernel*np.exp(-.5*((x+.8-.159)/.031)**2)
    ramp = np.clip(t/.14,0,1)*np.clip((2.84-t)/.215,0,1)
    return glow*ramp*ramp*(3-2*ramp)


def composite(raw,lines,size=768):
    def resize(a):
        return np.maximum(0.,cv2.resize(a,(size,size),interpolation=cv2.INTER_CUBIC))
    raw,lines = resize(raw),resize(lines)
    red = raw[:,:,2]
    detail = ((.003+red)/(.003+cv2.GaussianBlur(red,(0,0),7)))**.68
    warm = np.clip(6*raw[:,:,0]/(.003+red),0,1)
    base = 14*detail*red
    rgb = np.stack([base*(.003+.08*warm**2),base*(.06+.36*warm),base*1.7],axis=2)
    rgb += lines[:,:,None]*np.array([.32,3.,8.0])
    rgb = (rgb/(1.+rgb))**.67
    small = cv2.resize(rgb,(192,192),interpolation=cv2.INTER_AREA)
    bloom = .30*cv2.GaussianBlur(small,(0,0),4)+.36*cv2.GaussianBlur(small,(0,0),18)
    color = rgb+cv2.resize(bloom,(size,size))*(1-rgb)
    return np.uint8(np.clip(255*color+[15,6,5],0,255))


def front_camera(i):
    s = np.clip((i/24-.22)/1.5,0.,1.)
    a = s*s*(3.-2.*s)
    angle = np.deg2rad(32.-14.*a)
    basis = np.array([[0.,1.,0.],[-np.sin(angle),0.,np.cos(angle)],
                      [-np.cos(angle),0.,-np.sin(angle)]])
    return basis,np.array([.8,.8,.74-.15*a]),1.60-.10*a


def frame(run,film,i,front=False):
    if front:
        heat,source,h = fields(run,i)
        view = front_camera(i)
        raw = integrate(heat,source,h,*view,448,256)
        np.save(film/'linear'/f'front_{i:04}.npy',raw)
    else:
        view = camera(i,False)
        with np.load(run/'results'/'fields'/f'{i:04}.npz') as data:
            heat,h = data['heat'],float(data['h'])
        raw = np.load(film/'linear'/f'blossom_{i:04}.npy')
    accent = filaments((i+1)/24,len(heat))*(.72+.7*np.minimum(heat,2.))
    lines = integrate(heat,accent,h,*view,len(raw),256)[:,:,2]
    return composite(raw,lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    parser.add_argument('film',type=Path)
    parser.add_argument('--ffmpeg',default=shutil.which('ffmpeg'))
    parser.add_argument('--follow',action='store_true')
    parser.add_argument('--front',action='store_true')
    args = parser.parse_args()
    settings = json.loads((args.film/'settings.json').read_text())
    if not args.ffmpeg or settings['run']!=args.run.name or settings['steps']!=256:
        parser.error('Check input run, 256-step camera and ffmpeg')
    folder = args.film/('front' if args.front else 'gold')
    folder.mkdir(exist_ok=False)
    for i in range(72):
        if args.follow:
            for _ in range(180):
                if (args.film/'zenith'/f'{i:04}.png').is_file():
                    break
                time.sleep(1)
        write(folder/f'{i:04}.png',frame(args.run,args.film,i,args.front))
    encode(folder,args.ffmpeg,768,768)


if __name__=='__main__':
    main()
