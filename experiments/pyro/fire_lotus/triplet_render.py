"""Orthographic flyover and fixed zenith study of a coupled three-petal source."""
import argparse
from pathlib import Path
import json
import shutil
import time

import cv2
import numpy as np

from .detail_render import integrate, encode
from .ember_grade import ember
from .render import write


def camera(frame,zenith):
    progress = frame/71
    eased = progress*progress*(3-2*progress)
    az = np.deg2rad(0 if zenith else 11-20*eased)
    tilt = np.deg2rad(90 if zenith else 42+19*eased)
    right = np.array([np.cos(az),np.sin(az),0.])
    depth = np.array([-np.sin(az)*np.cos(tilt),np.cos(az)*np.cos(tilt),-np.sin(tilt)])
    basis = np.stack([-np.cross(right,depth),right,depth],axis=1)
    return basis,np.array([.8,.8,.64]),1.54 if zenith else 1.46+.08*eased


def fields(run,i):
    with np.load(run/'results'/'fields'/f'{i:04}.npz') as data:
        if not np.isclose(data['time'],(i+1)/24):
            raise ValueError('Unexpected simulation time')
        heat, fuel, light = data['heat'], data['fuel'], data['emission']
        light *= .25+2*np.exp(-((heat-.63)/.19)**2)+1.7*np.exp(-((fuel-.45)/.14)**2)
        return heat, light, float(data['h'])


def project(vol,i,zenith,pixels,steps):
    return integrate(*vol,*camera(i,zenith),pixels,steps)


def display(raw,size,exposure):
    linear = np.maximum(0.,cv2.resize(raw,(size,size),interpolation=cv2.INTER_CUBIC))
    return ember(linear,exposure,.65,.32)


def render(args):
    out = args.output
    out.mkdir(parents=True,exist_ok=False)
    for sub in ('blossom','zenith','linear'):
        (out/sub).mkdir()
    settings = dict(run=args.run.name,exposure=args.exposure,pixels=args.pixels,steps=args.steps,
                    frames=72,fps=24,output_size=768)
    (out/'settings.json').write_text(json.dumps(settings,indent=2),encoding='utf8')
    for i in range(72):
        if args.follow:
            next_field = args.run/'results'/'fields'/f'{i+1:04}.npz'
            while not next_field.exists():
                status = json.loads((args.run/'run.json').read_text(encoding='utf8'))['status']
                if status=='succeeded':
                    break
                if status!='running':
                    raise RuntimeError(status)
                time.sleep(2)
        vol = fields(args.run,i)
        for name in ('blossom','zenith'):
            raw = project(vol,i,name=='zenith',args.pixels,args.steps)
            np.save(out/'linear'/f'{name}_{i:04}.npy',raw)
            write(out/name/f'{i:04}.png',display(raw,768,args.exposure))
    for sub in ('blossom','zenith'):
        encode(out/sub,args.ffmpeg,768,768)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--exposure',type=float,default=16.)
    parser.add_argument('--steps',type=int,default=256)
    parser.add_argument('--pixels',type=int,default=480)
    parser.add_argument('--ffmpeg',default=shutil.which('ffmpeg'))
    parser.add_argument('--follow',action='store_true')
    options = parser.parse_args()
    if not options.ffmpeg:
        parser.error('Specify --ffmpeg')
    render(options)
