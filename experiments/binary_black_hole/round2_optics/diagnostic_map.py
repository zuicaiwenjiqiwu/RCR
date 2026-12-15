"""Finite-background camera ray diagnostics (no capture inference)."""

import numpy as np

from engines.binary_black_hole.physics.ray import tetrad
from experiments.binary_black_hole.causal.rays import rhs, Status


def pixel_grid(n):
    x = (np.arange(n)+.5)*2/n-1
    u,v = np.meshgrid(x,-x)
    return np.stack([u,v],axis=-1)


def ray_grid(model,time,uv, *, max_step=.16, duration=28., radius=13., position=(9.,0.,.35), field=.78):
    # Finite screen, inward camera sight along the normal tetrad x axis.
    if not (np.isfinite([time,max_step,duration,radius,field]).all()
            and min(max_step,duration,field)>0 and np.linalg.norm(position)<radius):
        raise ValueError("Invalid ray grid bounds")
    g = model.metric(time, position)
    e = tetrad(g)
    uv=np.asarray(uv,dtype=float)
    if uv.ndim<1 or uv.shape[-1]!=2 or not np.isfinite(uv).all():
        raise ValueError("Invalid ray grid directions")
    direction = np.concatenate([-np.ones(uv.shape[:-1]+(1,)), field*uv],axis=-1).reshape(-1,3)
    direction /= np.linalg.norm(direction,axis=1)[:,None]
    c = (e[0]-direction@e[1:])@g
    state=np.column_stack([np.broadcast_to(position,(len(c),3)),c])
    status=np.zeros(len(c), np.int8)
    reasons=np.zeros(len(c),np.int8)  # 0 time budget; 1 background crossing; 2 untrusted state-size guard; 3 invalid/integration error
    travel=np.zeros(len(c))
    peak=np.zeros(len(c))
    redshift=np.full(len(c),np.nan)
    stages=int(np.ceil(duration/max_step))
    h=-duration/stages
    for i in range(stages):
        ids=np.flatnonzero(status==0)
        if not len(ids):break
        ids=ids[reasons[ids]==0]
        if not len(ids):break
        t=time+i*h
        y=state[ids]
        flags=status[ids]
        a,_,err=rhs(model,t,y,flags)
        b,_,_=rhs(model,t+h/2,y+h*a/2,flags)
        c,_,_=rhs(model,t+h/2,y+h*b/2,flags)
        d,_,_=rhs(model,t+h,y+h*c,flags)
        new=y+h/6*(a+2*b+2*c+d)
        # Guard numerical failure without reporting a shadow; stop only even
        # on a divergent state, never call capture.
        near=(flags==0)&(np.max(abs(new),axis=1)>1e4)
        reasons[ids[near]]=2
        bad=(flags==0)&~np.isfinite(new).all(1)
        flags[bad]=Status.INTEGRATION_FAILED
        cross=(flags==0)&~near&(np.linalg.norm(new[:,:3],axis=1)>=radius)
        ids_cross=np.flatnonzero(cross)
        if len(ids_cross):
            p=y[cross,:3]; dp=new[cross,:3]-p
            pd=np.sum(p*dp,axis=1); dd=np.sum(dp*dp,axis=1)
            fraction=(radius**2-np.sum(p*p,axis=1))/(np.sqrt(pd**2+dd*(radius**2-np.sum(p*p,axis=1)))+pd)
            end=y[cross]+fraction[:,None]*(new[cross]-y[cross])
            # Exact finite-radius spatial intersection of a chord. The
            # covector and coordinate time are only linear approximations.
            for n,j in enumerate(ids_cross):
                tag=flags[j:j+1]
                _, en, er=rhs(model,t+h*fraction[n],end[n:n+1],tag)
                if tag[0]==0:
                    status[ids[j]]=flags[j]=Status.ESCAPED
                    reasons[ids[j]]=1
                    state[ids[j]]=end[n]
                    redshift[ids[j]]=1/en[0]
                    travel[ids[j]]=i*(-h)-h*fraction[n]
                    peak[ids[j]]=max(peak[ids[j]],er[0])
        good=(flags==0)&~near
        state[ids[good]]=new[good]
        travel[ids[good]]=(i+1)*(-h)
        peak[ids]=np.maximum(peak[ids],err)
        status[ids]=flags
        reasons[ids[~np.isin(flags,[0,Status.ESCAPED])]]=3
    shape=uv.shape[:-1]
    return dict(uv=uv, xyz=state[:,:3].reshape(shape+(3,)), status=status.reshape(shape),
                end_reason=reasons.reshape(shape), travel_time=travel.reshape(shape),
                observer_over_emitter_frequency=redshift.reshape(shape), peak_null_error=peak.reshape(shape))


def magnification(data, radius, field):
    """Finite-radius solid-angle magnification proxy; keep only escaped stencils."""
    p=data["xyz"]/radius
    good=data["status"]==Status.ESCAPED
    u=data["uv"][0,:,0]
    v=data["uv"][:,0,1]
    a,b = np.gradient(p,v,u,axis=(0,1),edge_order=2)
    jac=np.sum(p*np.cross(b,a),axis=-1)
    ok=good[1:-1,1:-1]&good[:-2,1:-1]&good[2:,1:-1]&good[1:-1,:-2]&good[1:-1,2:]
    # true camera dOmega / skew-plane du dv, not a flat pinhole approximation
    camera=field**2/(1+field**2*np.sum(data["uv"]**2,axis=-1))**1.5
    ratio=np.full(good.shape,np.nan)
    denom=abs(jac[1:-1,1:-1]); mask=ok&(denom>1e-9)
    ratio[1:-1,1:-1][mask]=camera[1:-1,1:-1][mask]/denom[mask]
    return ratio
