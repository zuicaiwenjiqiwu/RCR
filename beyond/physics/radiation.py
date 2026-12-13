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
    # src/radiation.js. Integrate Planck B_lambda; output relative to Y(6500 K).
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


def sky_rgb(direction,shift,status=None,*,temperature=6500.,**options):
    """A deterministic synthetic source, not a survey of the Milky Way.

    The source (a band and finite-angular-width star clusters) is fixed in
    KS Cartesian direction on a stationary distant sphere. No blue horizon
    rim is applied here. Input direction must refer to the *source*, not pixel.
    """
    d=np.asarray(direction,dtype=float)
    g=np.asarray(shift,dtype=float)
    mask=(np.asarray(status)==0) if status is not None else g>0
    out=np.zeros_like(d)
    x,y,z=d[mask].T
    lat=.221*x+.478*y+.850*z+.035*np.sin(8*x-5*y)
    band=np.exp(-.5*(lat/.095)**2)
    clouds=.65+.22*np.sin(15*x+4*y-5*z)+.12*np.cos(31*y-17*z)
    light=.007+.066*band*clouds
    # Smooth projected constellations: three continuous angular waves with
    # incommensurate phases. Finite spots, no pixel-dependent random noise.
    stars=np.zeros_like(x)
    for u,v,f in [(x+.29*z,y-.19*z,107.),(y+.31*x,z+.18*x,154.),(z+.11*y,x-.37*y,222.)]:
        s=f*u+1.8*np.sin(17*v)+.8*np.sin(43*u)
        t=f*v+2.3*np.sin(21*u)+np.cos(38*v)
        stars+=np.exp(-18*(2-np.cos(s)-np.cos(t)))*(.55+.45*np.sin(89*u+131*v))**3
    light+=stars*(.9+band)
    t_emit=temperature*(1.+.17*np.sin(67*x+31*y+99*z))
    out[mask]=light[:,None]*blackbody_rgb(g[mask]*t_emit)
    if status is not None:
        out[np.asarray(status)>=4]=[1.,0.,1.]
    return out
