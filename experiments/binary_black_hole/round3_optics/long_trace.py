"""E24: one coordinate-time trajectory per pixel for every budget and guard."""

from enum import IntEnum
import numpy as np

from engines.binary_black_hole.physics.ray import tetrad
from experiments.binary_black_hole.causal.rays import rhs, Status

BUDGETS = 28,52,80,120,160
CAPS = 10.,100.,1.e4
POSITION = (9.,0.,.35)
FIELD = .78
RADIUS = 13.


class Reason(IntEnum):
    BUDGET = 0
    SPHERE = 1
    MOMENTUM_GUARD = 2
    METRIC_INVALID = 3
    TIME_DOMAIN = 4
    INTEGRATION_FAILURE = 5


def direction(uv, field=FIELD):
    uv=np.asarray(uv,float)
    if uv.ndim==0 or uv.shape[-1]!=2 or not np.isfinite(uv).all():
        raise ValueError("Invalid screen directions")
    a=np.concatenate([-np.ones(uv.shape[:-1]+(1,)),field*uv],axis=-1)
    return a/np.linalg.norm(a,axis=-1,keepdims=True)


def trace_budget(model,time,uv, *, budgets=BUDGETS, step=.25, caps=CAPS,
                 position=POSITION, field=FIELD, radius=RADIUS):
    """Accepted-step momentum guards; lower guards are counterfactual first stops.

    `reason[budget,cap,...]` carries all cases; `terminal_*` are the actual
    integration at the highest guard. No reason denotes physical capture.
    """
    budgets=np.asarray(budgets,float); caps=np.asarray(caps,float)
    if (budgets.ndim!=1 or caps.ndim!=1 or not budgets.size or not caps.size or not np.isfinite(step)
            or step<=0 or not np.isfinite(budgets).all() or not np.isfinite(caps).all()
            or budgets[0]<=0 or caps[0]<=0 or np.any(np.diff(budgets)<=0) or np.any(np.diff(caps)<=0)
            or not np.allclose(budgets/step,np.rint(budgets/step),rtol=0,atol=1e-9)
            or not np.linalg.norm(position)<radius):
        raise ValueError("Expected increasing positive budgets divisible by step and increasing caps")
    uv=np.asarray(uv,float); shape=uv.shape[:-1]
    g=model.metric(time,position); e=tetrad(g)
    cov=(e[0]-direction(uv,field).reshape(-1,3)@e[1:])@g
    n=len(cov)
    active=np.ones(n,bool)
    state=np.column_stack([np.broadcast_to(position,(n,3)),cov])
    hit_t=np.full(n,np.inf)
    reasons=np.zeros(n,np.int8)
    res=np.zeros(n)
    peak=np.zeros(n)
    stage_peak=np.zeros(n)
    frequency=np.full(n,np.nan)
    cap_time=np.full((len(caps),n),np.inf)
    cap_null=np.full_like(cap_time,np.nan)
    snapshot_null=np.empty((len(budgets),n))
    def hold(ids,tt,tag):
        active[ids]=False
        hit_t[ids]=tt
        reasons[ids]=tag
    bi=0
    for i in range(1,int(round(budgets[-1]/step))+1):
        ids=np.flatnonzero(active)
        if ids.size:
            old=state[ids]
            t=time-(i-1)*step
            flags=np.zeros(ids.size,dtype=np.int8)
            def evaluate(s,z,accepted=False):
                vel,energy,err=rhs(model,s,z,flags)
                err=np.where(np.isfinite(err),err,0.)
                stage_peak[ids]=np.maximum(stage_peak[ids],err)
                if accepted:
                    res[ids]=np.maximum(res[ids],err)
                return vel,energy
            a,_=evaluate(t,old,True)
            b,_=evaluate(t-step/2,old-step*a/2)
            c,_=evaluate(t-step/2,old-step*b/2)
            d,_=evaluate(t-step,old-step*c)
            new=old-step/6*(a+2*b+2*c+d)
            evaluate(t-step,new,True)
            flags[(flags==0)&~np.isfinite(new).all(1)]=Status.INTEGRATION_FAILED
            for s, reason in ((Status.METRIC_INVALID,Reason.METRIC_INVALID),
                              (Status.TIME_DOMAIN_EXCEEDED,Reason.TIME_DOMAIN),
                              (Status.INTEGRATION_FAILED,Reason.INTEGRATION_FAILURE)):
                # Last accepted step time, not a measured first exit event.
                hold(ids[flags==s],(i-1)*step,reason)
            good=flags==0
            amp=np.max(abs(new[:,3:]),axis=1)
            peak[ids[good]]=np.maximum(peak[ids[good]],amp[good])
            for j,cap in enumerate(caps):
                mask=good&(amp>cap)&np.isinf(cap_time[j,ids])
                cap_time[j,ids[mask]]=i*step
                cap_null[j,ids[mask]]=res[ids[mask]]
            guard=good&(amp>caps[-1])
            hold(ids[guard],i*step,Reason.MOMENTUM_GUARD)
            crossed=good&~guard&(np.linalg.norm(new[:,:3],axis=1)>=radius)
            for j in np.flatnonzero(crossed):
                p=old[j,:3]; v=new[j,:3]-p
                z=p@v; r=radius**2-p@p
                f=r/(np.sqrt(z*z+r*(v@v))+z)
                end=old[j]+f*(new[j]-old[j])
                tag=np.zeros(1,np.int8)
                _,en,err=rhs(model,t-step*f,end[None],tag)
                k=ids[j]
                if tag[0]==0 and np.isfinite(en[0]) and en[0]>0:
                    hold(k,(i-1+f)*step,Reason.SPHERE)
                    state[k]=end
                    frequency[k]=1/en[0]
                    res[k]=max(res[k],err[0])
                else:
                    hold(k,(i-1)*step,Reason.INTEGRATION_FAILURE)
            remaining=active[ids]
            state[ids[remaining]]=new[remaining]
        if i==int(round(budgets[bi]/step)):
            snapshot_null[bi]=res
            bi+=1
            if bi==len(budgets):
                break
    reason=np.zeros((len(budgets),len(caps),n),np.int8)
    elapsed=np.empty_like(reason,dtype=float)
    residual=np.empty_like(elapsed)
    for i,b in enumerate(budgets):
        for j in range(len(caps)):
            stop=(cap_time[j]<=b)&(cap_time[j]<=hit_t)
            done=(hit_t<=b)&~stop
            reason[i,j]=np.where(stop,Reason.MOMENTUM_GUARD,np.where(done,reasons,Reason.BUDGET))
            elapsed[i,j]=np.minimum(b,np.minimum(hit_t,cap_time[j]))
            residual[i,j]=np.where(stop,cap_null[j],snapshot_null[i])
    return dict(budgets=budgets,caps=caps,reason=reason.reshape((*reason.shape[:2],)+shape),
                elapsed=elapsed.reshape((*elapsed.shape[:2],)+shape),
                residual=residual.reshape((*residual.shape[:2],)+shape),
                terminal_xyz=state[:,:3].reshape((*shape,3)), frequency=frequency.reshape(shape),
                max_covector=peak.reshape(shape), max_stage_null=stage_peak.reshape(shape), uv=uv)
