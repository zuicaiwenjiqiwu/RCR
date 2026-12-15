import numpy as np
from scipy.spatial import cKDTree

_COLD_ANGULAR_SCALE = 2.1


def flux(magnitude, zero_point=1.):
    return zero_point * np.power(10., -.4*np.asarray(magnitude))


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
