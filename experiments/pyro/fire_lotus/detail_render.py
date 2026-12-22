"""Matched orthographic comparison and single-petal preview, 72 frames at 24 fps."""
import argparse
import json
from pathlib import Path
import shutil
import time
import subprocess

import cv2
from numba import njit, prange
import numpy as np

from engines.pyro.physics import sample
from .render import BASIS, CENTRE, SPAN, BG, write


@njit(parallel=True,cache=True)
def integrate(heat, emission, h, basis, centre, span, pixels, steps):
    """Midpoint ray samples with a per-cell emission/absorption solution."""
    out = np.zeros((pixels,pixels,3))
    ds = 2.8/steps
    n = heat.shape[0]
    for row in prange(pixels):
        for col in range(pixels):
            a = ((row+.5)/pixels-.5)*span
            b = ((col+.5)/pixels-.5)*span
            x0 = (centre[0]+a*basis[0,0]+b*basis[0,1])/h-.5
            y0 = (centre[1]+a*basis[1,0]+b*basis[1,1])/h-.5
            z0 = (centre[2]+a*basis[2,0]+b*basis[2,1])/h-.5
            trans = 1.
            red = green = blue = 0.
            for k in range(steps):
                s = (k+.5-steps/2)*ds/h
                x = x0+s*basis[0,2]
                y = y0+s*basis[1,2]
                z = z0+s*basis[2,2]
                if not (-.5<=x<n-.5 and -.5<=y<n-.5 and -.5<=z<n-.5):
                    continue
                temp = sample(heat,x,y,z)
                tau = 2.8*temp*ds
                alpha = -np.expm1(-tau)
                weight = trans*ds*(alpha/tau if tau>0 else 1.)
                trans *= 1.-alpha
                source = sample(emission,x,y,z)
                if source>0:
                    val = weight*source
                    warm = min(1.,max(0.,(temp-.06)/1.85))
                    red += val
                    green += val*(.055+.59*warm**1.6)
                    blue += val*(.004+.19*warm**3)
            out[row,col,0] = blue
            out[row,col,1] = green
            out[row,col,2] = red
    return out


def image_field(path,frame,pixels,steps):
    with np.load(path/'results'/'fields'/f'{frame:04}.npz') as data:
        if not np.isclose(data['time'],(frame+1)/24):
            raise ValueError('Unexpected frame time')
        heat, fuel, light = data['heat'], data['fuel'], data['emission']
        light *= .25+2*np.exp(-((heat-.63)/.19)**2)+1.7*np.exp(-((fuel-.45)/.14)**2)
        return integrate(heat,light,float(data['h']),BASIS,CENTRE,SPAN,pixels,steps)


def grade(raw, exposure):
    # Soft shoulder and a separate, low-amplitude halo. No per-frame auto exposure.
    small = cv2.resize(raw,(160,160),interpolation=cv2.INTER_AREA)
    halo = cv2.GaussianBlur(small,(0,0),7)
    a = exposure*(raw+.09*cv2.resize(halo,raw.shape[:2]))
    rgb = (a/(1.+a))**.55
    return np.uint8(np.clip(rgb*(255-np.array(BG))+BG,0,255))


def encode(folder,ffmpeg,width,height,frames=72):
    path = folder.with_suffix('.mp4')
    subprocess.run([ffmpeg,'-v','error','-n','-framerate','24','-i',str(folder/'%04d.png'),
                    '-frames:v',str(frames),'-c:v','libx264','-crf','14','-pix_fmt','yuv420p',
                    '-movflags','+faststart',str(path)],check=True)
    cap = cv2.VideoCapture(str(path))
    count = 0
    while True:
        ok,frame = cap.read()
        if not ok:
            break
        count += 1
        if frame.shape[:2]!=(height,width):
            raise ValueError('Bad video dimensions')
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if count!=frames or fps!=24:
        raise ValueError((path,count,fps))
    print(path,count,fps,width,height)


def render(args):
    out = args.output
    settings = dict(runs=[p.name for p in args.runs],pixels=args.pixels,steps=args.steps,
                    exposure=args.exposure,frames=72,fps=24)
    if out.exists():
        if json.loads((out/'settings.json').read_text())!=settings:
            raise ValueError('Different render settings or input runs')
    else:
        out.mkdir(parents=True)
        (out/'settings.json').write_text(json.dumps(settings,indent=2))
    for sub in ('linear','flame','comparison','controls'):
        (out/sub).mkdir(exist_ok=True)
    for i in range(args.start,args.stop):
        name = f'{i:04}.png'
        if (out/'controls'/name).exists():
            raise FileExistsError(name)
        if args.follow:
            # Only consume completed fields. The next step or successful exit acts as a barrier.
            while not (args.runs[-1]/'results'/'fields'/f'{i+1:04}.npz').exists():
                status = json.loads((args.runs[-1]/'run.json').read_text(encoding='utf8'))['status']
                if status=='succeeded':
                    break
                if status=='failed':
                    raise RuntimeError('Simulation failed')
                time.sleep(3)
        imgs = []
        for idx,root in enumerate(args.runs):
            quality = args.pixels*3//4 if idx in (0,4) else args.pixels//2
            raw = image_field(root,i,quality,args.steps)
            if idx in (0,4):
                raw = np.maximum(0.,cv2.resize(raw,(args.pixels,)*2,interpolation=cv2.INTER_CUBIC))
            if idx==4:
                np.save(out/'linear'/f'{i:04}.npy',raw)
                write(out/'flame'/name,grade(raw,args.exposure))
            imgs.append(grade(raw,args.exposure))
        both = np.hstack([imgs[0],imgs[4]])
        for x,label in [(16,'64^3   /   E02'),(16+args.pixels,'128^3   /   GUIDED')]:
            cv2.putText(both,label,(x,32),cv2.FONT_HERSHEY_SIMPLEX,.52,(225,228,232),1,cv2.LINE_AA)
        write(out/'comparison'/name,both)
        panels = []
        for img,label in zip(imgs,['E02','MacCormack','+ confinement','+ local guide']):
            panel = cv2.resize(img,(args.pixels//2,)*2,interpolation=cv2.INTER_AREA)
            cv2.putText(panel,label,(14,23),cv2.FONT_HERSHEY_SIMPLEX,.48,(225,228,232),1,cv2.LINE_AA)
            panels.append(panel)
        write(out/'controls'/name,np.vstack([np.hstack(panels[:2]),np.hstack(panels[2:])]))
    if args.stop==72:
        for name in ('flame','comparison','controls'):
            encode(out/name,args.ffmpeg,args.pixels*(2 if name=='comparison' else 1),args.pixels)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('runs',type=Path,nargs=5)
    parser.add_argument('--pixels',type=int,default=640)
    parser.add_argument('--steps',type=int,default=256)
    parser.add_argument('--exposure',type=float,default=10.)
    parser.add_argument('--ffmpeg',default=shutil.which('ffmpeg'))
    parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--stop',type=int,default=72)
    parser.add_argument('--follow',action='store_true')
    options = parser.parse_args()
    if not options.ffmpeg or not 0<=options.start<options.stop<=72 or options.pixels%2:
        parser.error('Check FFmpeg, frame range and even image size')
    render(options)
