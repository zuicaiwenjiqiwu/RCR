"""E36: independent array FP64 full tensor d_i g for ADM-SKS (fixed t)."""
import numpy as np

from .candidates import Candidate
from .metric import FLAT
from .orbit import blend


def term_with_gradient(point, mass, a, center, velocity):
    """A boosted 2H l l^T and its spatial gradients [..., i, mu, nu]."""
    v=np.asarray(velocity, dtype=float)
    v2=v@v
    if not (0 <= v2 < 1 and np.isfinite(a) and mass > 0):
        raise ValueError("Invalid Kerr parameters or boost")
    ga=1/np.sqrt(1-v2)
    jac=np.eye(3)+ga**2/(ga+1)*np.outer(v,v)
    y=(np.asarray(point,dtype=float)-center)@jac
    x,w,z=np.moveaxis(y,-1,0)
    b=(y*y).sum(-1)-a*a
    disc=np.hypot(b,2*a*z)
    u=(b+disc)/2
    if not (np.isfinite(u)&(u>0)&(disc>0)).all():
        raise ValueError("Kerr coordinate disk or invalid point")
    r=np.sqrt(u)
    den=u*u+a*a*z*z
    s=2*mass*r*u/den
    ell=np.stack(((r*x+a*w)/(u+a*a),(r*w-a*x)/(u+a*a),z/r),axis=-1)
    cov=np.concatenate(((ga*(1-ell@v))[...,None],ell@jac-ga*v),axis=-1)
    outer=cov[..., :,None]*cov[...,None,:]
    blocks=[]
    for dx,dw,dz in jac:
        du=2*(u*(dx*x+dw*w+dz*z)+a*a*z*dz)/disc
        dr=du/(2*r)
        dl=np.stack(((dr*x+r*dx+a*dw-ell[...,0]*du)/(u+a*a),
                     (dr*w+r*dw-a*dx-ell[...,1]*du)/(u+a*a),
                     (dz-ell[...,2]*dr)/r),axis=-1)
        dcov=np.concatenate(((-ga*(dl@v))[...,None],dl@jac),axis=-1)
        ds=s*(3*dr/r-2*(u*du+a*a*z*dz)/den)
        cross=dcov[..., :,None]*cov[...,None,:]
        blocks.append(ds[...,None,None]*outer+s[...,None,None]*(cross+cross.swapaxes(-1,-2)))
    return s[...,None,None]*outer,np.stack(blocks,axis=-3)


def metric_gradient(model, t, point):
    """Full diagnostic tensor; excludes V2, arbitrary models and time derivatives."""
    if type(model) is not Candidate or model.model!="adm" or not np.isfinite(t):
        raise ValueError("Expected fixed ADM candidate and finite t")
    o=model.orbit
    af=o.mf*o.chi
    if t>=o.common+model.end:
        zero=np.zeros(3)
        return term_with_gradient(point,o.mf,af,zero,zero)[1]
    w=blend((t-o.common-model.start)/(model.end-model.start))
    bodies=o.bodies(t)
    if len(bodies) not in (1,2):
        raise ValueError("Expected one or two sources")
    terms=[term_with_gradient(point,(1-w)*m+w*o.mf/len(bodies),(1-w)*a+w*af,
                              (1-w)*center,(1-w)*v) for m,a,center,v in bodies]
    grad=sum(d for _,d in terms)
    if len(bodies)==2:
        g=sum((g for g,_ in terms),FLAT)
        shift=np.linalg.solve(g[...,1:,1:],g[...,1:,:1])[...,0]
        grad[...,0,0]=(2*np.einsum("...ij,...j->...i",grad[...,0,1:],shift)
                       -np.einsum("...j,...ijk,...k->...i",shift,grad[...,1:,1:],shift)
                       +grad[...,0,0]/(2+g[...,0,0,None])**2)
    if not np.isfinite(grad).all():
        raise ValueError("Nonfinite gradient")
    return grad
