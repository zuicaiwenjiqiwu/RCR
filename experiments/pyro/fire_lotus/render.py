"""Orthographic emission/absorption and matched diagnostic views for E01/E02."""
import argparse
from pathlib import Path
import shutil
import subprocess

import cv2
import numpy as np
from scipy.ndimage import affine_transform

from engines.pyro.physics import SIZE

SIDE = 640
BG = (19, 13, 11)  # BGR
RIGHT = np.array([np.cos(.45),-np.sin(.45),0.])
DEPTH = np.array([np.sin(.45),np.cos(.45),0.]) * np.cos(.55) - np.array([0.,0.,np.sin(.55)])
UP = np.cross(RIGHT, DEPTH)
BASIS = np.stack([-UP,RIGHT,DEPTH],axis=1)
CENTRE = np.array([.78,.8,.78])
SPAN = 1.72


def march(heat, light, ds):
    # Per-segment optical depth. Map heat to linear RGB through an artistic ramp.
    tau = 2.8*heat*ds
    trans = np.exp(tau-np.cumsum(tau,axis=-1))
    scale = -np.expm1(-tau)/np.maximum(tau,1.e-14)
    band = trans*light*np.where(tau==0,1,scale)*ds
    warm = np.clip((heat-.06)/1.85,0,1)
    return np.stack([np.sum(band*c,axis=-1) for c in
                     (.004+.19*warm**3,.055+.59*warm**1.6,1.)],axis=-1)


def volume(data, view):
    heat, light, fuel = data['heat'], data['emission'], data['fuel']
    # Display-only transfer function. Emphasize the intermediate heat and fuel bands.
    light = light*(.25+2*np.exp(-((heat-.63)/.19)**2)+1.7*np.exp(-((fuel-.45)/.14)**2))
    if view=='hero':
        dims = np.array([144,144,96])
        step = np.array([SPAN,SPAN,2.4])/dims
        matrix = BASIS*step/data['h']
        offset = CENTRE/data['h']-.5-matrix@((dims-1)/2)
        def transform(a):
            return np.maximum(0,affine_transform(a,matrix,offset,output_shape=tuple(dims),order=3))
        return march(transform(heat),transform(light),step[2])
    axes = (2,0,1) if view=='side' else (2,1,0)
    def orient(a):
        b = a.transpose(axes)[::-1]
        return b if view=='side' else b[:,:,::-1]
    return march(orient(heat),orient(light),float(data['h']))


def display(linear, exposure=21.):
    a = np.maximum(0,cv2.resize(linear,(SIDE,SIDE),interpolation=cv2.INTER_CUBIC))
    glow = cv2.GaussianBlur(cv2.resize(a,(160,160)),(0,0),7)
    a += .18*cv2.resize(glow,(SIDE,SIDE))
    rgb = (1-np.exp(-a*exposure))**.55
    return np.uint8(np.clip(rgb*(255-np.array(BG))+BG,0,255))


def line(img, pts, color, thickness=1):
    cv2.polylines(img,[np.rint(pts).astype(np.int32)],False,color,thickness,cv2.LINE_AA)


def geometry(mesh, section):
    hero = np.full((SIDE,SIDE,3),BG,np.uint8)
    xy = SIDE*(.5+(mesh-CENTRE)@BASIS[:,[1,0]]/SPAN)
    for i,row in enumerate(xy[::2]):
        line(hero,row,(47,91+i*3,181+i*2))
    for i,row in enumerate(xy[:,::2].transpose(1,0,2)):
        line(hero,row,(144,213,255) if i in (0,10,20) else (72,129,216),2 if i%10==0 else 1)
    grid = np.sqrt(section.T[::-1]/max(1.e-15,section.max()))
    image = cv2.resize(grid,(SIDE,SIDE),interpolation=cv2.INTER_NEAREST)
    image = np.uint8(image[:,:,None]*np.array([146,122,32])+BG)
    line(image,SIDE*np.stack([mesh[:,20,0],SIZE-mesh[:,20,2]],axis=1)/SIZE,(159,222,255),2)
    return hero,image


def write(path, img):
    if not cv2.imwrite(str(path),img):
        raise IOError(path)


def pair(left,right,labels,t):
    img = np.concatenate([left,right],axis=1)
    cv2.line(img,(SIDE,0),(SIDE,SIDE),(50,46,44))
    for pos,label in zip((24,SIDE+24),labels):
        cv2.putText(img,label,(pos,36),cv2.FONT_HERSHEY_SIMPLEX,.57,(219,228,238),1,cv2.LINE_AA)
    cv2.putText(img,f'{t:05.2f} s',(2*SIDE-115,SIDE-25),cv2.FONT_HERSHEY_SIMPLEX,.52,(185,184,185),1,cv2.LINE_AA)
    return img


def encode(folder, ffmpeg):
    path = folder.with_suffix('.mp4')
    subprocess.run([ffmpeg,'-v','error','-n','-framerate','24','-i',str(folder/'%04d.png'),
                    '-c:v','libx264','-crf','15','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],check=True)
    cap = cv2.VideoCapture(str(path))
    count = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        count += 1
        if frame.shape[:2] != (SIDE,SIDE if folder.name=='flame' else SIDE*2):
            raise ValueError("Unexpected dimensions")
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if count!=72 or fps!=24:
        raise ValueError((path,count,fps))
    print(path,count,fps,flush=True)


def main():
    parser = argparse.ArgumentParser()
    for key in ('source','control','jet','output'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--ffmpeg',default=shutil.which('ffmpeg'))
    args = parser.parse_args()
    if not args.ffmpeg:
        parser.error('Supply --ffmpeg or add ffmpeg to PATH')
    folders = [args.output/key for key in ('geometry','comparison','flame','side','front')]
    args.output.mkdir(parents=True,exist_ok=False)
    for folder in folders:
        folder.mkdir()
    with np.load(args.source/'geometry.npz') as data:
        mesh,sections = data['mesh'],data['slices']
    for i in range(72):
        t = (i+1)/24
        filename = f'{i:04}.png'
        write(folders[0]/filename,pair(*geometry(mesh[i+1],sections[i+1]),('E01    /    SURFACE','Y = 0.80 m    /    SOURCE SLAB'),t))
        views = {k:[] for k in ('hero','side','front')}
        for root in (args.control,args.jet):
            with np.load(root/'results'/'fields'/f'{i:04}.npz') as data:
                if abs(float(data['time'])-t)>1.e-10:
                    raise ValueError("Frame mismatch")
                for key in views:
                    raw = volume(data,key)
                    views[key].append(display(raw))
                    if key=='hero' and root==args.jet:
                        np.save(args.output/f'linear_bgr_{i:04}.npy',raw)
        labels = ('E02    /    U = 0.00 m/s','U = 1.25 m/s')
        for folder,key in zip((folders[1],folders[3],folders[4]),views):
            write(folder/filename,pair(*views[key],labels,t))
        write(folders[2]/filename,views['hero'][1])
    for folder in folders:
        encode(folder,args.ffmpeg)


if __name__=='__main__':
    main()
