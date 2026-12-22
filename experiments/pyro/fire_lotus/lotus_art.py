"""Art pass on the linear nine-petal render. No changes to the simulation."""
import argparse
from pathlib import Path

import cv2
import numpy as np
from numba import njit

from .detail_render import encode
from .lotus_fire import layer
from .lotus_shape import FPS, FRAMES
from .nine import ease
from .nine_render import camera
from .render import write

SIZE = 480
Y, X = np.indices((SIZE, SIZE), dtype=np.float32) + .5
NOISE = np.random.default_rng(481).standard_normal((512, 512)).astype('f')


def noise(x, y):
    return cv2.remap(NOISE, x.astype('f'), y.astype('f'), cv2.INTER_CUBIC,
                     borderMode=cv2.BORDER_WRAP)


def blur(a, s):
    return cv2.GaussianBlur(a, (0, 0), s)


@njit(cache=True)
def raster(mesh, n):
    # Frontmost intersection, with barycentric surface coordinates.
    out = np.zeros((n,n,4), np.float32)
    out[:,:,0] = 10.
    count, nu, nv, _ = mesh.shape
    for k in range(count):
        for i in range(nu-1):
            for j in range(nv-1):
                for h in (0,1):
                    a = mesh[k,i+h,j+h]
                    b = mesh[k,i+1,j]
                    c = mesh[k,i,j+1]
                    dy, dx = b[0]-a[0], b[1]-a[1]
                    ey, ex = c[0]-a[0], c[1]-a[1]
                    det = dy*ex-dx*ey
                    if abs(det)<1.e-9:
                        continue
                    for y in range(max(0,int(min(a[0],b[0],c[0]))),min(n,1+int(max(a[0],b[0],c[0])))):
                        for x in range(max(0,int(min(a[1],b[1],c[1]))),min(n,1+int(max(a[1],b[1],c[1])))):
                            p = ((y+.5-a[0])*ex-(x+.5-a[1])*ey)/det
                            q = ((x+.5-a[1])*dy-(y+.5-a[0])*dx)/det
                            if min(p,q,1-p-q) < -1.e-7:
                                continue
                            r = 1-p-q
                            z = r*a[2]+p*b[2]+q*c[2]
                            if z < out[y,x,0]:
                                out[y,x,0] = z
                                out[y,x,1] = k+1
                                out[y,x,2] = (i+p+r*h)/(nu-1)
                                out[y,x,3] = (j+q+r*h)/(nv-1)*2-1
    return out


def draw(raw, i, view):
    t = (i+1)/FPS
    basis, origin, span = camera(i, view, True)
    mesh = np.concatenate([layer(t,False), layer(t,True)])
    projected = (mesh-origin) @ basis
    projected[...,:2] = SIZE*(.5+projected[...,:2]/span)
    # Refract the projected interfaces with continuously rising hot air.
    nx = noise(X*.049,Y*.033+4*t)
    ny = noise(X*.087,Y*.069+8*t)
    coords = cv2.remap(raster(projected,SIZE), X-.5+1.35*nx+.68*ny,
                       Y-.5+1.6*ny+1.1*nx,cv2.INTER_NEAREST)
    depth, idx, u, v = coords.transpose(2,0,1)
    inner = (idx>6).astype('f')
    mask = (idx>0).astype('f')
    # Moving wisps in petal space, finer and faster near the tip.
    s = 6*v + 23*idx
    f = 7*u - 3*t + 13*idx
    curl = noise(s*.48, f*.63)
    s += .8*curl
    turbulent = noise(s,f) + .56*noise(2.2*s,1.6*f-t) + .32*noise(5*s,3*f-3*t)
    fire = np.clip(.48+.42*turbulent+.16*ny,.03,1.7)
    # Local recess behind each rim; edges stay legible where petals overlap.
    edge = np.zeros_like(mask)
    for k in range(1,10):
        part = (idx==k).astype('f')
        edge += part*(1-blur(part,5))
    recess = np.exp(-((edge-.24)/.135)**2)
    rim = np.clip((edge-.37)*7,0,1) + .25*np.exp(-((abs(v)-.96)/.046)**2)
    raw = np.maximum(0,cv2.resize(raw,(SIZE,SIZE),interpolation=cv2.INTER_CUBIC))
    light = raw[:,:,2]
    glow = np.minimum(3.,16*light*((.004+light)/(.004+blur(light,5)))**.65)
    energy = mask*ease(t,.02,.46)*(.26+.74*ease(u,.04,.68))
    body = energy*(.23+.87*glow)*fire**1.8*(1-.97*recess)
    lines = energy*rim*(.14+fire**2)*1.3
    red = glow*(.78-.66*mask)*(1-.92*recess)+body*2.7+lines*2
    green = glow*(.062-.046*mask)+body*(.17+.30*inner)+lines*(.53+.78*inner)
    blue = glow*.002+body*.012+lines*(.055+.20*inner)
    # Independently lit central flame, projected above the original burner.
    center = (np.array([.8,.8,.312])-origin) @ basis
    cy,cx = SIZE*(.5+center[:2]/span)
    x,y = (X-cx)*span/SIZE,(Y-cy)*span/SIZE
    n = noise(x*58,y*31+6*t)+.48*noise(x*109,y*61+11*t)
    stretch = 1.+np.clip(-y/.065,0,1)*1.25*abs(basis[2,0])
    r = np.hypot(x+.011*n,y/stretch)
    reveal = ease(t,3.55,4.85)
    dark = reveal*np.exp(-(np.hypot(x,y/stretch)/.115)**6)
    core = reveal*np.exp(-1.75*(r/.054)**2)*np.exp(.72*n)*5
    channels = np.stack([blue,green,red],axis=2)*(1-.998*dark[:,:,None])
    channels += core[:,:,None]*np.array([.28,1.56,3.8],dtype='f')
    channels = blur(channels,.83)
    rgb = (channels/(1+channels))**.72
    rgb += (1-rgb)*(.34*blur(rgb,3)+.25*blur(rgb,13))
    return np.uint8(np.clip(255*rgb+[12,6,5],0,255))


@njit(cache=True)
def petal_shadow(coords, rings, scale=1.):
    """Estimate one-sided occlusion from neighbouring petals in the same ring."""
    h,w = coords.shape[:2]
    shade = np.zeros((h,w),np.float32)
    for y in range(h):
        for x in range(w):
            k = int(coords[y,x,1])
            if not k:
                continue
            total = 0.
            for dy,dx in ((0,4),(0,-4),(4,0),(-4,0),(3,3),(3,-3),(-3,3),(-3,-3)):
                for step in (1,2,3,4):
                    cy,cx = y+round(dy*step*scale),x+round(dx*step*scale)
                    if not (0<=cy<h and 0<=cx<w):
                        break
                    other = int(coords[cy,cx,1])
                    if other==k:
                        continue
                    if other and rings[k]==rings[other]:
                        gap = coords[y,x,0]-coords[cy,cx,0]
                        total += (5-step)*min(1.,max(.17,.56+gap*14))
                    break
            shade[y,x] = min(1.,total/12.)
    return shade


def incandescent(raw, i, view, *, scene=None, separate=False, size=SIZE):
    """Broad, advecting highlights in the petal body, with no contour pass."""
    scale = size/SIZE
    if size == SIZE:
        xpix,ypix = X,Y
    else:
        ypix,xpix = np.indices((size,size),dtype=np.float32)+.5
    xx,yy = xpix/scale,ypix/scale
    t = (i+1)/FPS
    if scene is None:
        basis, origin, span = camera(i, view, True)
        mesh = np.concatenate([layer(t,False), layer(t,True)])
    else:
        (basis, origin, span), mesh, ends = scene
    projected = (mesh-origin) @ basis
    projected[...,:2] = size*(.5+projected[...,:2]/span)
    a = noise(.069*xx,.044*yy+4*t)
    b = noise(.14*xx+.38*a,.088*yy+7*t)
    c = noise(.32*xx+.57*b,.23*yy+11*t)
    if size == SIZE:
        px = X-.5+1.55*a+.81*b+.6*c
        py = Y-.5+2.1*b+1.2*c+.8*a
    else:
        px = xpix-.5+scale*(1.55*a+.81*b+.6*c)
        py = ypix-.5+scale*(2.1*b+1.2*c+.8*a)
    surface = raster(projected,size)
    coords = cv2.remap(surface,px,py,cv2.INTER_NEAREST)
    _, idx, u, v = coords.transpose(2,0,1)
    inner = (idx>6).astype('f')
    mask = (idx>0).astype('f')
    # Stretch the rolling fire texture along the petal rather than its outline.
    s = 10*v+27*idx
    f = 7*u-3.2*t+18*idx
    s += .82*noise(.41*s,.68*f)+.33*b
    grain = (.44*noise(s,f)+.32*noise(2.4*s,2.3*f-t)
             +.22*noise(5*s,4*f-3*t)+.26*b+.22*c)
    light = cv2.resize(raw[:,:,2].astype('f'),(size,size),interpolation=cv2.INTER_CUBIC)
    light = np.maximum(0,cv2.remap(light,px,py,cv2.INTER_LINEAR))
    plume = np.minimum(3.,15*light*(.8+.24*a+.17*b+.11*c).clip(.1,2))
    burn = ease(t,0.,.46)
    # A wide gradient through the whole petal separates overlapping roots and tips.
    # Broad shadow on the outer flames behind the inner cup.
    overlap = cv2.resize(blur(cv2.resize(inner,(120,120),interpolation=cv2.INTER_AREA),5),
                         (size,size))
    shade = 1-.68*(1-inner)*np.minimum(1,2.25*overlap)
    if scene is not None:
        shade = np.ones_like(mask)
        for boundary in ends[:-1]:
            above = (idx>boundary).astype('f')
            coverage = cv2.resize(above,(120,120),interpolation=cv2.INTER_AREA)
            shadow = cv2.resize(blur(coverage,3.7),(size,size))
            shade *= 1-.76*(1-above)*np.minimum(1,2.35*shadow)
        inner = np.searchsorted(ends,idx).astype('f')/(len(ends)-1)
    heat = (.16+2.3*u**2.25+.32*v*v*u)*(1+.28*inner)
    if separate:
        rings = np.searchsorted(ends,np.arange(len(mesh)+1))
        shadow = blur(petal_shadow(surface,rings,scale),2.1*scale)
        shadow = cv2.remap(shadow,px,py,cv2.INTER_LINEAR)
        shade *= np.exp(-3.9*shadow)
        # A broad crest and a rolled, dimmer flank follow each moving surface.
        crest = np.exp(-((v+.16)/.50)**2)
        heat *= (.24+1.06*crest+.21*(1-v))*(1+.10*np.sin(4*idx))
        heat *= 1+.35*(1-ease(t,1.4,2.9))
    body = heat*(.64+.48*np.sqrt(plume))*np.exp(.68*grain)
    power = (plume*(1.05-.94*mask)+mask*burn*body)*shade
    # Carry small tongues above the surface; retain the simulated ambient fire.
    tail = cv2.remap(power,xpix-.5+scale*1.6*b,ypix-.5+scale*np.maximum(0,5+3*a+2*b),
                     cv2.INTER_LINEAR)
    power = .86*power+.29*tail
    if separate:
        power *= 1-.35*shadow
    center = (np.array([.8,.8,.31])-origin) @ basis
    cy,cx = size*(.5+center[:2]/span)
    x,y = (xpix-cx)*span/size,(ypix-cy)*span/size
    r = np.hypot(x+.006*b,y/(1+.47*abs(basis[2,0]))+.005*c)
    reveal = ease(t,3.45,4.85)
    if scene is not None:
        reveal = ease(t,4.65,5.72)
        r *= 1.36
    power *= 1-.95*reveal*np.exp(-(r/.121)**4)
    power += reveal*np.exp(-(r/.057)**2)*(.68+.32*b+.20*c).clip(.1,1.4)
    power = blur(power,.62*scale**.5)
    # Roll through deep red, orange, pale yellow and incandescent white.
    rgb = 1-np.exp(-np.stack([.102*power**1.85,.56*power**1.32,3.4*power],axis=2))
    small = cv2.resize(power,(120,120),interpolation=cv2.INTER_AREA)
    haze = cv2.resize(.63*blur(small,2)+.55*blur(small,7)+.82*blur(small,17),(size,size))
    rgb += (1-rgb)*(1-np.exp(-haze[:,:,None]*np.array([.035,.137,.59],dtype='f')))
    return np.uint8(np.clip(255*rgb+[20,10,12],0,255))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--frames',type=int,nargs='+')
    parser.add_argument('--ffmpeg',default='ffmpeg')
    parser.add_argument('--incandescent',action='store_true')
    args = parser.parse_args()
    render = incandescent if args.incandescent else draw
    cv2.setNumThreads(4)
    args.output.mkdir(parents=True,exist_ok=False)
    for view in ('bloom','zenith'):
        folder = args.output/view
        folder.mkdir()
        for i in args.frames or range(FRAMES):
            raw = np.load(args.source/'linear'/f'{view}_{i:04}.npy')
            write(folder/f'{i:04}.png',render(raw,i,view))
        if not args.frames:
            encode(folder,args.ffmpeg,SIZE,SIZE,frames=FRAMES)


if __name__ == '__main__':
    main()
