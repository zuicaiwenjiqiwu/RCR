"""Independent synthetic far skies. No detector PSF, exposure or geometry here.

Angular coordinates use +Z north, +X at longitude zero. A is +1. Catalog
fluxes use arbitrary but consistent angular-integrated units; no claim of
absolute photometric calibration or measured spectra. See docs/research.
"""
import numpy as np
from scipy.ndimage import map_coordinates
from .stars import StarField, _synthetic, _COLD_ANGULAR_SCALE
from .catalog import read_catalog
from .nebula import bake_nebula


class Sky:
    def __init__(self, seed=42, *, catalog=None, magnitude_limit=7.0,
                 atlas_width=896, depth=16, selection=None, fractions=(None, None),
                 nebula_sides=(True, True), illumination=True, haze=True):
        self.nebula_sides = dict(zip((1, -1), nebula_sides, strict=True))
        self.haze = haze
        if selection is not None and set(selection) != {"1", "-1"}:
            raise ValueError("selection must specify both skies")
        if catalog and (selection is not None or fractions[0] not in (None, 1)):
            raise ValueError("star selection applies to synthetic skies only")
        self.seed = int(seed)
        self.atlas_width,self.depth=atlas_width,depth
        self.provenance = {1:"synthetic" if catalog is None else "external Gaia-format CSV",
                           -1:"synthetic"}
        self.fields={}
        for side in (1,-1):
            stars=(read_catalog(catalog,limit=magnitude_limit) if side==1 and catalog
                   else _synthetic(self.seed,side,magnitude_limit))
            if self.provenance[side] == "synthetic":
                has_lamp = side == -1 and magnitude_limit >= .2
                n = len(stars[0]) - int(has_lamp)
                fraction = fractions[0 if side == 1 else 1]
                if fraction is not None and not 0 <= fraction <= 1:
                    raise ValueError("expected star fraction in [0,1]")
                if selection is not None:
                    entry = selection[str(side)]
                    indices = entry["kept_indices"]
                    if (entry["background"] != n or len(indices) != entry["kept"]
                            or len(set(indices)) != len(indices)
                            or any(type(i) is not int or not 0 <= i < n for i in indices)
                            or (fraction is not None and abs(n*fraction - len(indices)) >= 1)):
                        raise ValueError("star selection inconsistent with sky or requested fraction")
                else:
                    count = n if fraction is None else round(n*fraction)
                    indices = (list(range(n)) if count == n else
                               sorted(np.random.default_rng(self.seed+500+side).choice(n,count,replace=False)))
                if has_lamp and illumination and (selection is None or selection[str(side)]["illumination"]):
                    indices = [*indices, n]
                stars = tuple(a[indices] for a in stars)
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
                if self.haze and self.provenance[side] == "synthetic":
                    lat=point[:,2]-(.47 if side==1 else -.72)*point[:,1]
                    haze=.00030+.0027*np.exp(-.5*(lat/.20)**2)
                    color+=haze[:,None]*np.array([.76,.88,1.16],np.float32)
            if nebula and self.nebula_sides[side]:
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
