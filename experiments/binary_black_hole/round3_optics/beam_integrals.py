"""E28 affine Sachs diagnostics with a coordinate-lookback parameter."""

import itertools

import numpy as np
from scipy.integrate import solve_ivp

from engines.binary_black_hole.optics.jacobi import camera_basis, geometry, screen_tidal
from .long_trace import direction, FIELD, POSITION, RADIUS


# Group the 33 coordinate stencil points into the three distinct time slices.
# For Candidate this reuses each orbit evaluation instead of resampling it
# for every spatial stencil point. geometry() retains the original algebra.
_OFFSETS=tuple(p for p in itertools.product((-1,0,1),repeat=4)
               if sum(q!=0 for q in p)<=2)
_SLICES=tuple((t,np.array([p[1:] for p in _OFFSETS if p[0]==t])) for t in (-1,0,1))


def batched_geometry(model,q,h):
    sampled={}
    for dt, xyz in _SLICES:
        g=model.metric(q[0]+h*dt,q[1:]+h*xyz)
        sampled.update(((dt,*offset),v) for offset,v in zip(xyz,g))

    class At:
        def metric(self,t,x):
            return sampled[tuple(np.rint((np.r_[t,x]-q)/h).astype(int))]

    return geometry(At(),q,h)


def beam_integrals(model,t,uv,travel, *, stencil=.006, rtol=2e-7, step=.85,
                   position=POSITION, radius=RADIUS, field=FIELD, floor=1e-12):
    """Return integrals only if the independent beam reaches the finite sphere.

    Normalize past affine tangent by unit camera-observed energy; lookback
    tau is a numerical reparametrization, d lambda/d tau = -1/k^t.
    """
    q=np.r_[t,position]
    if not (np.isfinite([t,travel,step,rtol,floor]).all() and min(travel,step,rtol,floor)>0):
        raise ValueError("Invalid beam parameters")
    k,e=camera_basis(model.metric(t,q[1:]),direction(uv,field))
    # xyz, past null tangent, parallel screen, D, D' (affine), and cumulative:
    # lambda, Ricci L1, Weyl L1, Ricci squared, Weyl squared
    initial=np.r_[q[1:],k,e.ravel(),[0.]*4,np.eye(2).ravel(),[0.]*5]
    worst=np.zeros(4)
    def deriv(tau,y):
        p,k,e,d,v=np.split(y[:23],[3,7,15,19])
        e=e.reshape(2,4)
        if not np.isfinite(y).all() or k[0]>=0:
            raise ValueError("Invalid beam tangent")
        g,con,r,ric=batched_geometry(model,np.r_[t-tau,p],stencil)
        cov=g@k
        if np.max(abs(cov))>1e4:
            raise ValueError("Beam momentum guard")
        total,a,b=screen_tidal(r,ric,k,e)
        na,nb=np.linalg.norm(a),np.linalg.norm(b)
        defect=np.array([abs(k@g@k),np.max(abs(e@g@k)),
                         np.max(abs(e@g@e.T-np.eye(2))),abs(np.trace(b))])
        worst[:]=np.maximum(worst,defect)
        return -np.r_[k[1:],-np.einsum("abc,b,c->a",con,k,k),
                      -np.einsum("abc,b,jc->ja",con,k,e).ravel(),v,
                      (total@d.reshape(2,2)).ravel(),[1.,na,nb,na*na,nb*nb]]/k[0]
    def sphere(tau,y):
        return np.linalg.norm(y[:3])-radius
    sphere.direction=1
    sphere.terminal=True
    try:
        sol=solve_ivp(deriv,(0.,travel+2.),initial,rtol=rtol,atol=rtol*.01,
                      max_step=step,method="DOP853",events=sphere,dense_output=True)
    except (ValueError,np.linalg.LinAlgError,FloatingPointError) as ex:
        return dict(status="beam_failure",reason=str(ex))
    if not sol.success or not len(sol.t_events[0]):
        return dict(status="beam_failure",reason=sol.message)
    final=sol.y[:,-1]
    lam,ra,wa,jr,jw=map(float,final[23:])
    det=np.linalg.det(sol.sol(np.linspace(0.,sol.t[-1],129))[15:19].T.reshape(-1,2,2))
    parity_changes=np.count_nonzero(np.diff(np.signbit(det[1:])))
    return dict(status="finite_sphere",travel=float(sol.t[-1]),xyz=final[:3].tolist(),affine=lam,
                ricci_l1=ra,weyl_l1=wa,j_ricci=jr,j_weyl=jw,
                eta_optical=ra/wa if wa>floor else None,
                squared_integral_ratio=jr/jw if jw>floor else None,
                eta_denominator_flag="ok" if wa>floor else "below_floor",
                squared_denominator_flag="ok" if jw>floor else "below_floor",
                max_defects=worst.tolist(),jacobi_det=float(det[-1]),
                jacobi_parity_reversals_sampled=int(parity_changes))
