"""Independent synthetic far skies. No detector PSF, exposure or geometry here.

Angular coordinates use +Z north, +X at longitude zero. A is +1. Catalog
fluxes use arbitrary but consistent angular-integrated units; no claim of
absolute photometric calibration or measured spectra. See docs/research.
"""
import csv
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates, zoom
from scipy.spatial import cKDTree


# Angular size is a source-scene parameter independent of screen and lens.
_COLD_ANGULAR_SCALE = 2.1


def flux(magnitude, zero_point=1.):
    return zero_point * np.power(10., -.4*np.asarray(magnitude))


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


def read_catalog(path, *, limit=7.0):
    """CSV subset from a single Gaia release: source_id,ra,dec,phot_g_mean_mag,bp_rp.

    ICRS degrees at one epoch. Do not mix photometric systems or vintages.
    IDs remain strings (int64 cannot round trip through floating point).
    Missing colour is explicitly mapped to a neutral proxy. No connection
    to a remote catalog is made. Use exact positions, no synthetic drift.
    """
    seen, records = set(), []
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            name = row["source_id"].strip()
            if not name or name in seen:
                raise ValueError("missing or duplicate source_id")
            seen.add(name)
            ra, de, mag = map(float,(row["ra"],row["dec"],row["phot_g_mean_mag"]))
            bp = float(row.get("bp_rp") or .8)
            if not np.isfinite([ra,de,mag,bp]).all() or not (0 <= ra < 360 and abs(de)<=90):
                raise ValueError("invalid photometry or coordinates")
            if mag <= limit:
                records.append((np.deg2rad(ra),np.deg2rad(de),mag,bp))
    a = np.asarray(records,dtype=float).reshape((-1,4))
    ra, de, mag, bp = a.T
    return np.column_stack((np.cos(de)*np.cos(ra), np.cos(de)*np.sin(ra), np.sin(de))), mag, bp


def _unit(v):
    return v/np.linalg.norm(v, axis=-1, keepdims=True)


def _palette(bp):
    # Linear RGB proxies for broad-band colours, not a Gaia spectral inversion.
    grid = [-.4,.15,.75,1.4,2.5,4.]
    colors = [[.44,.68,1.], [.68,.83,1.], [1.,.97,.88],
              [1.,.68,.39], [1.,.41,.18], [1.,.27,.10]]
    rgb = np.stack([np.interp(bp, grid, c) for c in np.asarray(colors).T],-1)
    return rgb/(rgb @ np.array([.2126,.7152,.0722]))[:,None]


def _synthetic(seed, side, limit):
    rng = np.random.default_rng(seed + (123 if side == 1 else 371))
    # This test sky is not real astrometry. One isotropic population plus
    # a tilted, narrow Galactic component. Samples are fixed across frames.
    n = 12800
    direction = _unit(rng.normal(size=(n,3)))
    m = n//2
    lon = rng.uniform(-np.pi,np.pi,m)
    lat = rng.normal(0, .16 if side==1 else .24, m)
    band = np.column_stack((np.cos(lon)*np.cos(lat),np.sin(lon)*np.cos(lat),np.sin(lat)))
    angle = .44 if side==1 else -.63
    co,si=np.cos(angle),np.sin(angle)
    direction[:m] = band @ np.array([[1,0,0],[0,co,si],[0,-si,co]])
    mag = np.clip(7.9+np.log10(rng.uniform(.00017,1.,n))/.42, -.5,7.9)
    bp = np.clip(rng.normal(.82,.71,n),-.45,3.4)
    keep = mag<=limit
    direction,mag,bp = direction[keep],mag[keep],bp[keep]
    if side == -1 and limit >= .2:
        # Match the centre of the illuminating source in the cold volume.
        u,v=np.linalg.solve([[.84,-.543],[.543,.84]],[-.14,.015])
        u,v=u*_COLD_ANGULAR_SCALE,v*_COLD_ANGULAR_SCALE
        r=(u*u+v*v)*.25
        star=np.array([1.-r,u,v])/(1.+r)
        direction=np.vstack([direction,star])
        mag=np.append(mag,.2)
        bp=np.append(bp,-.32)
    return direction,mag,bp


class StarField:
    """A continuous angular reconstruction of discrete sources on S².

    A normalized small-angle Gaussian is a *source-plane reconstruction*
    filter. Its sigma is not the detector PSF. Supersample small footprints;
    in caustic pixels this is an explicitly finite-source approximation.
    """
    def __init__(self, direction, mag, bp):
        self.tree = cKDTree(direction)
        f = flux(mag, .00023)[:,None] * _palette(bp)
        self.rgb = np.vstack((f, np.zeros((1,3)))).astype(np.float32)

    def sample(self, n, sigma):
        if not np.isfinite(sigma) or sigma<=0:
            raise ValueError("star sigma must be positive")
        # Query *all* sources touching the reconstruction disc, not just
        # the closest: caustic magnification must not merge unrelated IDs.
        img=np.zeros((len(n),3),dtype=np.float32)
        if not len(n) or not self.tree.n:
            return img
        dist,index=self.tree.query(n,k=2,distance_upper_bound=4.5*sigma)
        valid=np.flatnonzero(np.isfinite(dist[:,0]))
        if len(valid):
            w=np.exp(-.5*(dist[valid]/sigma)**2)/(2*np.pi*sigma*sigma)
            img[valid]=(w[:,:,None]*self.rgb[index[valid]]).sum(axis=1)
        # Rare crowded pixels. Chord-distance Gaussian has measure 2π r dr.
        crowded=np.flatnonzero(np.isfinite(dist[:,1]))
        if len(crowded):
            groups=self.tree.query_ball_point(n[crowded],4.5*sigma)
            ids=np.concatenate(groups).astype(int)
            target=np.repeat(crowded, [len(g) for g in groups])
            delta=n[target]-self.tree.data[ids]
            w=np.exp(-.5*np.einsum("ij,ij->i",delta,delta)/sigma**2)/(2*np.pi*sigma*sigma)
            img[crowded]=0.
            np.add.at(img, target, w[:,None]*self.rgb[ids])
        return img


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


class Sky:
    def __init__(self, seed=42, *, catalog=None, magnitude_limit=7.0,
                 atlas_width=896, depth=16):
        self.seed = int(seed)
        self.atlas_width,self.depth=atlas_width,depth
        self.provenance = {1:"synthetic" if catalog is None else "external Gaia-format CSV",
                           -1:"synthetic"}
        self.fields={}
        for side in (1,-1):
            stars=(read_catalog(catalog,limit=magnitude_limit) if side==1 and catalog
                   else _synthetic(self.seed,side,magnitude_limit))
            self.fields[side]=StarField(*stars)

    def sample(self,direction,universe,*,stars=True,nebula=True,star_sigma=.0013):
        """Sample (...,3) directions and broadcastable ±1 labels; 0 is invalid/black."""
        d=np.asarray(direction,dtype=np.float64)
        if d.shape[-1:]!=(3,):
            raise ValueError("direction must end in xyz")
        n=d.reshape(-1,3)
        world=np.broadcast_to(universe,d.shape[:-1]).ravel()
        if not np.isin(world,[-1,0,1]).all():
            raise ValueError("expected universe labels in -1,0,+1")
        out=np.zeros_like(n,dtype=np.float32)
        for side in (1,-1):
            ix=np.flatnonzero(world==side)
            if not len(ix):
                continue
            point=n[ix]
            lengths=np.linalg.norm(point,axis=-1,keepdims=True)
            if not np.isfinite(lengths).all() or (lengths==0).any():
                raise ValueError("invalid direction in active universe")
            point=point/lengths
            color=np.zeros((len(ix),3),dtype=np.float32)
            if stars:
                color+=self.fields[side].sample(point,star_sigma)
                # Never mix a synthetic unresolved background into catalog mode.
                if self.provenance[side] == "synthetic":
                    lat=point[:,2]-(.47 if side==1 else -.72)*point[:,1]
                    haze=.00030+.0027*np.exp(-.5*(lat/.20)**2)
                    color+=haze[:,None]*np.array([.76,.88,1.16],np.float32)
            if nebula:
                atlas,through=bake_nebula(self.seed,side,self.atlas_width,self.depth)
                h,w=through.shape
                u,v=(2*point[:,1:]/np.maximum(1+point[:,:1],1.e-10)).T
                if side == -1:
                    u,v=u/_COLD_ANGULAR_SCALE,v/_COLD_ANGULAR_SCALE
                ids=np.flatnonzero((abs(u)<1.26)&(abs(v)<.86)&(point[:,0]>-.5))
                coords=np.stack(((v[ids]/.86+1)*.5*(h-1),(u[ids]/1.26+1)*.5*(w-1)))
                color[ids]*=map_coordinates(through,coords,order=1,mode="nearest")[:,None]
                for c in range(3):
                    color[ids,c]+=map_coordinates(atlas[...,c],coords,order=1,mode="nearest")
            out[ix]=color
        return out.reshape(d.shape)
