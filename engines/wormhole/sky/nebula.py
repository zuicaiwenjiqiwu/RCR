from functools import lru_cache
import numpy as np
from scipy.ndimage import zoom, map_coordinates

def slab(source, opacity, distance):
    """Return locally emitted intensity and transmittance of homogeneous slab."""
    j, a, ds = map(np.asarray, (source, opacity, distance))
    if any((x < 0).any() or not np.isfinite(x).all() for x in (j,a,ds)):
        raise ValueError("nonphysical slab")
    t = a * ds
    f = np.divide(-np.expm1(-t), t, where=t != 0, out=np.ones_like(t, dtype=float))
    return j * ds * f, np.exp(-t)


def hg(cos_angle, asymmetry=.36):
    """Henyey-Greenstein phase function, both directions along propagation."""
    if not -1 < asymmetry < 1:
        raise ValueError("abs(g) must be < 1")
    return (1-asymmetry**2)/(4*np.pi*(1+asymmetry**2-
            2*asymmetry*np.clip(cos_angle,-1,1))**1.5)


def _turbulence(rng, h, w, base, roughness):
    # Smooth, multiscale density fluctuations on the physical proxy volume.
    out = np.zeros((h,w),np.float32)
    for i in range(8):
        res = min(base*(2**i),h)
        nx = max(3,round(res*w/h))
        field = rng.standard_normal((res,nx),dtype=np.float32)
        out += roughness**i * zoom(field,(h/res,w/nx),order=3,mode="reflect")
        if res==h:
            break
    return (out-out.mean())/out.std()


@lru_cache(maxsize=6)
def bake_nebula(seed, side, width=896, depth=16):
    """Bake a bounded parallel-ray volume into a far-field angular patch.

    Dimensionless tangent coordinates (stereographic projection around +X).
    Three independent turbulent fields modulate an analytic 3-D shell and a
    foreground dust layer. A: emission in knots. B: optically thin incident
    light, approximate single scattering with HG and softened stellar source.
    These are hypothetical relative spectra, not a sky reconstruction.
    """
    if width < 32 or depth < 1 or side not in (-1,1):
        raise ValueError("invalid volume")
    rng = np.random.default_rng(seed + (151 if side==1 else 173))
    h = round(width*.68)
    v,u=np.mgrid[-.86:.86:complex(h), -1.26:1.26:complex(width)].astype(np.float32)
    noise=_turbulence(rng,h,width,4,.70)
    corr=_turbulence(rng,h,width,6,.78)
    knots=_turbulence(rng,h,width,10,.73)
    # Shift and curl the shell according to physical coordinates only. No
    # visibility masks, image-space lens edges or painted halo in this layer.
    if side==1:
        x=.91*u+.415*v+.04
        y=-.415*u+.91*v+.04
    else:
        x=.84*u-.543*v-.03
        y=.543*u+.84*v-.015
    X=x+.095*noise+.035*knots
    Y=y+.075*corr+.028*knots
    envelope=np.clip(np.minimum((1.26-abs(u))/.23,(.86-abs(v))/.18),0,1)
    envelope=envelope*envelope*(3-2*envelope)
    taper=np.exp(-1.7*(X/.83)**4-1.5*(Y/.48)**4)*envelope
    rgb=np.zeros((h,width,3),dtype=np.float32)
    trans=np.ones((h,width),dtype=np.float32)
    ds=1.35/depth
    for i in range(depth):
        z=-.675+(i+.5)*ds
        a=X+.069*z*knots
        b=Y+.088*z*noise+.03*z*z
        # Smooth z-dependence so the volume converges as depth increases.
        grain=np.exp(np.clip(.79*knots+.47*noise+.33*corr*z,-3.,2.1))
        if side==1:
            q=np.sqrt((a/.64)**2+((b-.11*np.sin(6*a))/.30)**2+(z/.41)**2)
            front=np.exp(-((q-.86)/.14)**2)
            ridge=np.exp(-((b+.053*np.cos(8*a)-.027*corr)/.106)**2-(z/.31)**2)
            gas=(.69*front+.51*ridge+.085*np.exp(-1.6*q*q))*taper*grain
            dust=11*np.exp(-((b+.035-.11*np.sin(4*a))/.061)**2-((z+.20)/.16)**2)
            alpha=.56*gas+dust*taper*np.clip(1+.55*noise,.1,3.)
            em=.68*gas**1.47
            secondary=.33*np.exp(-((a-.23)/.27)**2-((b-.06)/.21)**2)*gas
            j=em[...,None]*np.array([1.,.195,.090],np.float32)
            j+=secondary[...,None]*np.array([1.,.69,.29],np.float32)
        else:
            bow=b-.52*a*a+.12-.03*noise
            wall=np.exp(-((bow-.35*z*z)/.096)**2-((z-.04)/.36)**2)
            outer=np.exp(-((bow+.145-.31*z*z)/.056)**2-(z/.28)**2)
            density=(wall+.32*outer+.08*np.exp(-(b/.28)**2-(z/.39)**2))*grain*taper
            # Observer is at negative z. Softened blue-white star (finite
            # distance) illuminates the dust; extinction toward the observer
            # is integrated below, star-to-dust extinction is neglected.
            r2=(x+.17)**2+(y-.03)**2+(z-.16)**2+.031
            scattering=.90*density
            alpha=1.09*density
            illum=.56/r2
            em=scattering*hg((.16-z)/np.sqrt(r2),.43)*illum
            j=em[...,None]*np.array([.20,.71,1.65],np.float32)
        tau=alpha*ds
        f=np.divide(-np.expm1(-tau),tau,out=np.ones_like(tau),where=tau>0)
        rgb+=j*(trans*ds*f)[...,None]
        trans*=np.exp(-tau)
    return rgb,trans
