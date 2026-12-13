"""Backward Cartesian Kerr-Schild Hamiltonian reference, in float64.

The time coordinate and photon four-momentum use opposite conventions to
a future tangent: p.u_obs=+1. No universal stop at the outer horizon.
"""
from enum import IntEnum
import numpy as np
from .geometry import ETA, geometry, horizons, radius, safety_radius
from .radiation import sky_rgb


class Status(IntEnum):
    BACKGROUND_HIT=0
    SOURCE_HIT=1            # reserved for discrete sources, absent in this model
    MODEL_BOUNDARY=2        # inner guard or past-horizon asymptotic branch
    NO_SOURCE=3             # finite lookback: source sphere not reached in time
    MAX_STEPS=4
    NUMERICAL_FAILURE=5


def _field(x,a):
    X,Y,Z=x.T
    s=X*X+Y*Y+Z*Z-a*a
    D=np.sqrt(s*s+4*a*a*Z*Z)
    r=np.sqrt(.5*(s+D))
    q=r*r+a*a
    den=r**4+a*a*Z*Z
    H=r**3/den
    l=np.stack([(r*X+a*Y)/q,(r*Y-a*X)/q,Z/r],axis=1)
    return r,D,q,den,H,l


def _rhs(y,a):
    """Batched canonical derivative, exact spatial derivatives of H and l."""
    x=y[:,1:4]
    p=y[:,5:8]
    r,D,q,den,H,l=_field(x,a)
    dot=np.sum(l*p,axis=1)
    f=dot-y[:,4]
    t=2*H*f
    v=p-t[:,None]*l
    dr=r[:,None]*x
    dr[:,2]+=a*a*x[:,2]/r
    dr/=D[:,None]
    dH=(3/r-4*r**3/den)[:,None]*dr
    dH[:,2]-=2*a*a*x[:,2]/den
    dH*=H[:,None]
    dl=((p[:,0]*x[:,0]+p[:,1]*x[:,1]-2*r*(dot-l[:,2]*p[:,2]))/q
        -p[:,2]*l[:,2]/r)[:,None]*dr
    dl[:,0]+=(r*p[:,0]-a*p[:,1])/q
    dl[:,1]+=(a*p[:,0]+r*p[:,1])/q
    dl[:,2]+=p[:,2]/r
    dy=np.empty_like(y)
    dy[:,0]=-y[:,4]+t
    dy[:,1:4]=v
    dy[:,4]=0.
    dy[:,5:]=dH*(f*f)[:,None]+t[:,None]*dl
    return dy,r


def launch(state,directions):
    X=np.asarray(state['position'],dtype=float)
    a=float(state['spin'])
    F=np.asarray(state['tetrad'],dtype=float)
    g,_,_=geometry(X,a)
    if F.shape!=(4,4) or not np.max(np.abs(F@g@F.T-ETA))<1e-6 or F[0,0]<=0:
        raise ValueError("Invalid observer frame")
    d=np.asarray(directions,dtype=float)
    if d.shape[-1:]!=(3,) or not np.all(np.isfinite(d)):
        raise ValueError("Expected finite local unit vectors of shape (...,3)")
    norm=np.linalg.norm(d,axis=-1,keepdims=True)
    if np.any(np.abs(norm-1)>1.e-5):
        raise ValueError("Expected unit directions")
    k=-F[0]+(d/norm)@F[1:]
    return k@g


def _advance(Y,a,step):
    k1,r=_rhs(Y,a)
    h=(step*r/np.maximum(np.abs(k1[:,0]),np.linalg.norm(k1[:,1:4],axis=1)))[:,None]
    k2,_=_rhs(Y+.5*h*k1,a)
    k3,_=_rhs(Y+.5*h*k2,a)
    k4,_=_rhs(Y+h*k3,a)
    return Y+h/6*(k1+2*k2+2*k3+k4)


def trace_rays(state,directions,*,sky_radius=80.,max_steps=1200,step=.08,
               past_limit=200.,**sky_options):
    """Trace a bundle. Zero shift and zero direction mean 'not a sky hit'.

    Output shapes agree with directions (...,3). Use small tiles (e.g. 64²)
    or the compiled backend for large renders. Explicit caps define the model.
    """
    X=np.asarray(state['position'],dtype=float)
    a=float(state['spin'])
    rp,_=horizons(a)
    cut=safety_radius(a)
    if not (cut<radius(X,a)<sky_radius and sky_radius>2 and 0<step<=.25
            and past_limit>0 and np.all(np.isfinite([step,past_limit,sky_radius]))
            and isinstance(max_steps,(int,np.integer)) and max_steps>0):
        raise ValueError("Invalid observer, source radius or integrator limits")
    p=launch(state,directions)
    shape=p.shape[:-1]
    p=p.reshape(-1,4)
    n=len(p)
    Y=np.column_stack((np.broadcast_to(X,(n,4)),p))
    status=np.full(n,Status.MAX_STEPS,dtype=np.uint8)
    steps=np.zeros(n,dtype=np.int32)
    sky=np.zeros((n,3))
    shift=np.zeros(n)
    high_p=np.zeros(n,dtype=bool)
    idx=np.arange(n)
    with np.errstate(invalid='ignore',divide='ignore',over='ignore'):
        for t in range(1,max_steps+1):
            if not len(idx):
                break
            prev=Y[idx]
            y=_advance(prev,a,step)
            r=_field(y[:,1:4],a)[0]
            valid=np.isfinite(y).all(axis=1)&np.isfinite(r)&(y[:,0]<prev[:,0])
            past=X[0]-y[:,0]>=past_limit
            asym=(np.abs(r-rp)<1e-4)&(np.max(np.abs(y[:,5:]),axis=1)>1e4)
            boundary=valid&((r<=cut)|asym)
            hit=valid&(r>=sky_radius)&(y[:,4]>0)
            # Locate the oblate sky sphere on this chord, rather than
            # sampling at an arbitrary RK overshoot.
            if hit.any():
                st=prev[hit,1:4]
                delta=y[hit,1:4]-st
                inv=np.array([1/(sky_radius**2+a*a)]*2+[1/sky_radius**2])
                A=np.sum(delta*delta*inv,axis=1)
                B=np.sum(st*delta*inv,axis=1)
                C=np.sum(st*st*inv,axis=1)-1.
                u=np.clip(-C/(B+np.sqrt(np.maximum(B*B-A*C,0.))),0.,1.)
                point=st+delta*u[:,None]
                t_sky=prev[hit,0]+u*(y[hit,0]-prev[hit,0])
                reached=X[0]-t_sky < past_limit
                ii=idx[hit][reached]
                xyz=point[reached]
                sky[ii]=xyz/np.linalg.norm(xyz,axis=1)[:,None]
                H=sky_radius**3/(sky_radius**4+a*a*xyz[:,2]**2)
                shift[ii]=np.sqrt(1.-2*H)/p[ii,0]
                hit[hit]=reached
            done=~valid|past|boundary|hit
            Y[idx]=y
            steps[idx]=t
            status[idx[past]]=Status.NO_SOURCE
            status[idx[boundary]]=Status.MODEL_BOUNDARY
            high_p[idx[asym&valid]]=True
            status[idx[hit]]=Status.BACKGROUND_HIT
            status[idx[~valid]]=Status.NUMERICAL_FAILURE
            idx=idx[~done]
        k,_=_rhs(Y,a)
        denom=np.maximum(np.sum(Y[:,4:]**2,axis=1),1e-30)
        defect=np.abs(np.sum(Y[:,4:]*k[:,:4],axis=1))/denom
        lz0=X[1]*p[:,2]-X[2]*p[:,1]
        lzerr=np.abs(Y[:,1]*Y[:,6]-Y[:,2]*Y[:,5]-lz0)
    rgb=sky_rgb(sky,shift,status,**sky_options)
    return {k:v.reshape(shape+v.shape[1:]) for k,v in dict(
        direction=sky,shift=shift,status=status,steps=steps,rgb=rgb,
        null_defect=defect,lz_error=lzerr,past_horizon_guard=high_p).items()}


trace_many=trace_rays


def trace(state,direction,**kwargs):
    return {k:v.tolist() for k,v in trace_rays(state,direction,**kwargs).items()}
