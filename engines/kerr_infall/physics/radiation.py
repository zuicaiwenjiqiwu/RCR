"""Model source sky; linear spectral transport, no bloom, lens flare or grading."""
from functools import lru_cache
import numpy as np


def doppler_factor(p,u_obs,u_em):
    """Same tangent covector in a flat chart, or use [p_obs, p_em] if curved."""
    p=np.asarray(p)
    start,end=(p,p) if p.ndim==1 else p
    g=(start@u_obs)/(end@u_em)
    if not np.isfinite(g) or g<=0:
        raise ValueError("Nonphysical frequency ratio")
    return g


def shift_spectrum(spectrum,nu,g):
    if np.any(np.asarray(g)<=0) or np.any(np.asarray(nu)<=0):
        raise ValueError("Expected positive frequency and shift")
    return np.asarray(g)**3*spectrum(np.asarray(nu)/g)


@lru_cache(maxsize=1)
def _cie_table():
    # Wyman, Sloan & Shirley (2013) analytic CIE approximation, like
    # engines/kerr/src/radiation/radiation.js. Integrate Planck B_lambda; output relative to Y(6500 K).
    nm=np.arange(381.,781.,2.)
    def lobe(mu,left,right):
        return np.exp(-.5*((nm-mu)*np.where(nm<mu,left,right))**2)
    xyz=np.stack([
        .362*lobe(442,.0624,.0374)+1.056*lobe(599.8,.0264,.0323)-.065*lobe(501.1,.049,.0382),
        .821*lobe(568.8,.0213,.0247)+.286*lobe(530.9,.0613,.0322),
        1.217*lobe(437,.0845,.0278)+.681*lobe(459,.0385,.0725)],axis=1)
    tail=nm>670
    xyz[tail]=2**((670-nm[tail,None])/10)*np.array([.0874,.032,0])
    grid=np.arange(-12*128,12*128+1)/128
    T=6500.*2**grid[:,None]
    with np.errstate(over='ignore'):
        lut=((550/nm)**5/np.expm1(1.438776877e7/(nm*T)))@xyz
    rgb=(lut/lut[12*128,1])@np.array([[3.24097,-.969244,.05563],
                                      [-1.537383,1.875968,-.203977],
                                      [-.498611,.041555,1.056972]])
    return grid,np.maximum(rgb,0.)


def blackbody_rgb(T):
    """I_nu/nu^3 invariant -> observed Planck temperature g*T_emit."""
    grid,table=_cie_table()
    T=np.asarray(T,dtype=float)
    if np.any(~np.isfinite(T)) or np.any(T<0):
        raise ValueError("Invalid observed temperature")
    t=np.log2(np.maximum(T,1.)/6500.)
    return np.stack([np.interp(t,grid,c) for c in table.T],axis=-1)


def _hash(x,y,z):
    """Deterministic unsigned avalanche; no camera/frame/pixel dependence."""
    n=(x.astype(np.uint32)*np.uint32(374761393) +
       y.astype(np.uint32)*np.uint32(668265263) +
       z.astype(np.uint32)*np.uint32(1274126177))
    n=(n^(n>>16))*np.uint32(0x7feb352d)
    n=(n^(n>>15))*np.uint32(0x846ca68b)
    return n^(n>>16)


def _noise(x,y,z):
    """C1 3-D value noise, continuous across all faces including the poles."""
    i,j,k=(np.floor(t).astype(np.int32) for t in (x,y,z))
    def smooth(f):
        return f*f*(3-2*f)
    u,v,w=smooth(x-i),smooth(y-j),smooth(z-k)
    def plane(h):
        return ((1-v)*((1-u)*_hash(i,j,h)+u*_hash(i+1,j,h))
                + v*((1-u)*_hash(i,j+1,h)+u*_hash(i+1,j+1,h)))
    return ((1-w)*plane(k)+w*plane(k+1))*(1./4294967296.)-.5


def _stars(out,x,y,z,g,temperature,f,probability,gain):
    # Compact support fits within the cell, so no 27-neighbour lookup or
    # discontinuous tails. The unit sphere cuts these jittered 3-D kernels.
    u,v,w=f*x+12.61,f*y-8.24,f*z+2.83
    i,j,k=np.floor(u),np.floor(v),np.floor(w)
    h=_hash(i,j,k)
    sel=np.flatnonzero(h<probability*4294967296.)
    if sel.size==0:
        return
    h=h[sel]
    rnd=_hash(k[sel]+173,i[sel],j[sel]-69)
    rad=.155+.145*((rnd>>24)/255.)
    def axis(t,cell,bits):
        center=rad+(1.-2.*rad)*(((rnd>>bits)&255)/255.)
        return (t[sel]-cell[sel]-center)**2
    r2=(axis(u,i,0)+axis(v,j,8)+axis(w,k,16))/(rad*rad)
    lit=r2<1.
    ids=sel[lit]
    if ids.size==0:
        return
    lum=(1.-r2[lit])**4*gain*(.04+.96*((h[lit]&4095)/4095.)**4)
    t_emit=temperature*(.65+.88*(((h[lit]>>12)&4095)/4095.))
    out[ids]+=lum[:,None]*blackbody_rgb(g[ids]*t_emit)


def sky_rgb(direction,shift,status=None,*,temperature=6500.,**options):
    """A fixed synthetic emissive shell, not a survey of the Milky Way.

    The source is sampled at the ray endpoint. Dust and stars are continuous
    Cartesian fields restricted to the sphere. No blue horizon rim is applied.
    """
    d=np.asarray(direction,dtype=float)
    g=np.asarray(shift,dtype=float)
    mask=(np.asarray(status)==0) if status is not None else g>0
    out=np.zeros_like(d)
    x,y,z=d[mask].T
    redshift=g[mask]
    dust=(_noise(4*x,4*y,4*z)+.60*_noise(11*x,11*y,11*z)
          +.35*_noise(26*x,26*y,26*z)+.19*_noise(65*x,65*y,65*z))
    lat=.221*x+.478*y+.850*z+.12*dust
    band=np.exp(-.5*(lat/.104)**2+2.15*dust)
    light=.005+.050*band+.008*dust*dust
    rgb=light[:,None]*blackbody_rgb(redshift*temperature*(1.03+.13*dust))
    _stars(rgb,x,y,z,redshift,temperature,13.7,.105,2.8)
    _stars(rgb,y,-z,x,redshift,temperature,31.4,.185,1.4)
    _stars(rgb,z,x,-y,redshift,temperature,70.3,.285,.58)
    out[mask]=rgb
    if status is not None:
        out[np.asarray(status)>=4]=[1.,0.,1.]
    return out
