"""Optional warm grade for the single-petal linear camera output only."""
import argparse
import json
from pathlib import Path
import shutil

import cv2
import numpy as np

from .detail_render import encode
from .render import write


def ember(raw, exposure=14., contrast=.7, glow=.25):
    size = raw.shape[0]
    red = raw[:,:,2]
    average = cv2.GaussianBlur(red,(0,0),6*size/640)
    intensity = exposure*red*((.004+red)/(.004+average))**contrast
    warmth = np.clip(6*raw[:,:,0]/(.003+red),0,1)
    channels = np.stack([intensity*(.003+.12*warmth**2),
                         intensity*(.085+.55*warmth),intensity*1.6],axis=2)
    color = (channels/(1.+channels))**.69
    small = cv2.resize(color,(160,160),interpolation=cv2.INTER_AREA)
    halo = cv2.resize(cv2.GaussianBlur(small,(0,0),10),(size,size))
    return np.uint8(np.clip(255*(color+glow*halo*(1-color))+[12,7,6],0,255))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--ffmpeg',default=shutil.which('ffmpeg'))
    parser.add_argument('--exposure',type=float,default=14.)
    parser.add_argument('--contrast',type=float,default=.7)
    parser.add_argument('--glow',type=float,default=.25)
    args = parser.parse_args()
    if not args.ffmpeg:
        parser.error('Specify --ffmpeg')
    params = dict(exposure=args.exposure,contrast=args.contrast,glow=args.glow)
    args.output.mkdir(exist_ok=False)
    (args.output/'grade.json').write_text(json.dumps(params,indent=2))
    for i in range(72):
        raw = np.load(args.input/'linear'/f'{i:04}.npy')
        write(args.output/f'{i:04}.png',ember(raw,**params))
    encode(args.output,args.ffmpeg,raw.shape[1],raw.shape[0])


if __name__=='__main__':
    main()
