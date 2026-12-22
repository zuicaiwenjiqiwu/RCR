"""Four-ring render from the coupled Pyro fields."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .detail_render import integrate, encode
from .lotus_art import incandescent, SIZE
from .lotus_layers import COUNTS, phase, ring, parse_options
from .lotus_shape import FPS, FRAMES
from .nine import ease
from .nine_render import wait_field
from .render import write
from .triplet_render import fields

VIEWS = ('bloom','zenith')


def camera(t, view):
    if view=='zenith':
        tilt, az, span, height = 90.,0.,1.72,.46
    elif view=='low':
        tilt, az, span, height = 13.,5.,1.10+.61*ease(t,.42,2.32),.345
    else:
        s = ease(t,.65,6.1)
        tilt, az = 34.+23*s,8.+52*s
        span = 1.10+.66*ease(t,.42,2.32)
        height = .435+.105*ease(t,.2,.85)-.235*phase(t,3)
    phi, alpha = np.deg2rad([az,tilt])
    right = np.array([np.cos(phi),np.sin(phi),0.])
    ray = np.array([-np.sin(phi)*np.cos(alpha),np.cos(phi)*np.cos(alpha),-np.sin(alpha)])
    return np.stack([-np.cross(right,ray),right,ray],axis=1),np.array([.8,.8,height]),span


def render(args):
    command = json.loads((args.run/'run.json').read_text(encoding='utf8'))['command']
    source = Path(command[command.index('--source')+1])
    if source.is_file():
        with np.load(source) as data:
            if bool(data.get('spiral',False)) != args.spiral:
                raise ValueError('Render and source must use the same --spiral setting')
            if float(data.get('spiral_scale',1.)) != args.spiral_scale:
                raise ValueError('Render and source must use the same --spiral-scale')
    project = integrate
    if args.gpu:
        from .lotus_project import Projector
        project = Projector(args.gpu)
    pixels,steps = (1024,256) if args.size==1024 else (288,160)
    if args.steps is not None:
        if args.steps < 1:
            raise ValueError('Positive ray sample count required')
        steps = args.steps
    out = args.output
    out.mkdir(parents=True,exist_ok=False)
    settings = dict(vars(args),pixels=pixels,steps=steps,device=project.name if args.gpu else 'CPU')
    (out/'settings.json').write_text(json.dumps(settings,default=str,indent=2),encoding='utf8')
    for name in (*args.views,'linear'):
        (out/name).mkdir()
    ends = np.cumsum(COUNTS[::-1])
    for i in args.frames or range(FRAMES):
        t = (i+1)/FPS
        wait_field(args.run,i)
        vol = fields(args.run,i)
        mesh = np.concatenate([ring(t,k,spiral=args.spiral,spiral_scale=args.spiral_scale)
                               for k in reversed(range(len(COUNTS)))])
        for name in args.views:
            cam = camera(t,name)
            raw = project(*vol,*cam,pixels,steps)
            if not np.isfinite(raw).all() or raw.min()<0:
                raise FloatingPointError((i,name))
            np.save(out/'linear'/f'{name}_{i:04}.npy',raw)
            img = incandescent(raw,i,name,scene=(cam,mesh,ends),separate=args.separate,size=args.size)
            write(out/name/f'{i:04}.png',img)
    if not args.frames:
        for name in args.views:
            encode(out/name,args.ffmpeg,args.size,args.size,frames=FRAMES)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--frames',type=int,nargs='+')
    parser.add_argument('--views',nargs='+',choices=(*VIEWS,'low'),default=VIEWS)
    parser.add_argument('--separate',action='store_true')
    parser.add_argument('--size',type=int,choices=(SIZE,1024),default=SIZE)
    parser.add_argument('--steps',type=int,help='Midpoint samples per ray')
    parser.add_argument('--gpu',help='Unique substring of the OpenCL GPU name')
    parser.add_argument('--ffmpeg',default='ffmpeg')
    cv2.setNumThreads(4)
    render(parse_options(parser))
