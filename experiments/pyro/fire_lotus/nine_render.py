"""Natural emission only. All views use the same simulated volume and exposure."""
import argparse
import json
from pathlib import Path
import shutil
import time

import numpy as np

from .detail_render import encode, integrate
from .nine import FPS, FRAMES, ease
from . import lotus_shape
from .render import write
from .triplet_render import fields, display


def camera(i,name,lotus=False):
    t = (i+1)/FPS
    open_outer = ease(t,1.28,2.95)
    if lotus and name=='bloom':
        s = ease(t,.65,lotus_shape.INNER_END)
        tilt,az = 38.+11.*s,8.+52.*s
        outer = lotus_shape.phase(t,False)
        span = 1.26+.54*outer
        height = .60+.09*ease(t,.25,.95)-.18*outer
    elif name=='zenith':
        tilt,az,span,height = 90.,0.,1.55,.52
        if lotus:
            span = 1.82
    elif lotus and name=='front':
        tilt,az,span,height = 28.,4.,1.76,.545
    elif name=='front':
        tilt,az,span,height = 18.,0.,1.58,.635
    elif name=='bloom':
        s = ease(t,.65,3.65)
        tilt,az = 38.+11.*s,8.+52.*s
        rise = ease(t,.10,.80)
        span = .96+.53*rise+.12*open_outer
        height = .39+.33*rise-.16*open_outer
    else:
        raise ValueError(name)
    phi,alpha = np.deg2rad([az,tilt])
    right = np.array([np.cos(phi),np.sin(phi),0.])
    ray = np.array([-np.sin(phi)*np.cos(alpha),np.cos(phi)*np.cos(alpha),-np.sin(alpha)])
    return np.stack([-np.cross(right,ray),right,ray],axis=1),np.array([.8,.8,height]),span


def wait_field(run,i):
    # File i is closed before the next frame is created.
    while not (run/'results'/'fields'/f'{i+1:04}.npz').exists():
        status = json.loads((run/'run.json').read_text(encoding='utf8'))['status']
        if status=='succeeded':
            return
        if status!='running':
            raise RuntimeError(status)
        time.sleep(2)


def render(args):
    out = args.output
    out.mkdir(parents=True,exist_ok=False)
    views = args.views
    frames,size = (lotus_shape.FRAMES,480) if args.lotus else (FRAMES,768)
    for key in (*views,'linear'):
        (out/key).mkdir()
    settings = dict(run=args.run.name,views=views,exposure=args.exposure,
                    pixels=args.pixels,steps=args.steps,frames=frames,fps=FPS,output_size=size,
                    lotus=args.lotus)
    (out/'settings.json').write_text(json.dumps(settings,indent=2),encoding='utf8')
    for i in range(frames):
        if args.follow:
            wait_field(args.run,i)
        vol = fields(args.run,i)
        for name in views:
            raw = integrate(*vol,*camera(i,name,args.lotus),args.pixels,args.steps)
            if not np.isfinite(raw).all() or raw.min()<0:
                raise FloatingPointError((name,i))
            np.save(out/'linear'/f'{name}_{i:04}.npy',raw)
            write(out/name/f'{i:04}.png',display(raw,size,args.exposure))
    for name in views:
        encode(out/name,args.ffmpeg,size,size,frames=frames)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--exposure',type=float,default=16.)
    parser.add_argument('--steps',type=int,default=256)
    parser.add_argument('--pixels',type=int,default=480)
    parser.add_argument('--ffmpeg',default=shutil.which('ffmpeg'))
    parser.add_argument('--follow',action='store_true')
    parser.add_argument('--lotus',action='store_true',help='Seven-second overlapping lotus preview')
    parser.add_argument('--views',nargs='+',choices=('bloom','front','zenith'),
                        default=['bloom','front','zenith'])
    args = parser.parse_args()
    if not args.ffmpeg:
        parser.error('Supply --ffmpeg')
    render(args)
