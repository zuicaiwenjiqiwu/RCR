"""Affine optical Jacobi IVP with finite-difference curvature and parallel screen."""

import numpy as np
from scipy.integrate import solve_ivp

from ..physics.ray import tetrad


def camera_basis(g, direction):
    """Past affine tangent k with g(k,u)=1 and two orthonormal screen vectors."""
    e = tetrad(g)
    n = np.array(direction, dtype=float)
    if n.shape != (3,) or not np.isfinite(n).all() or not np.linalg.norm(n) > 0:
        raise ValueError("Expected nonzero finite local ray direction")
    n /= np.linalg.norm(n)
    x = np.eye(3)[np.argmin(abs(n))]
    x -= (x@n)*n
    x /= np.linalg.norm(x)
    return -e[0]+n@e[1:], np.stack([x, np.cross(n, x)])@e[1:]


def geometry(model, q, step):
    if not np.isfinite(step) or step <= 0:
        raise ValueError("Expected positive distance stencil")
    def at(q):
        return model.metric(q[0], q[1:])
    g = at(q)
    off = step*np.eye(4)
    plus = np.array([at(q+a) for a in off])
    minus = np.array([at(q-a) for a in off])
    d = (plus-minus)/(2*step)
    dd = np.empty((4, 4, 4, 4))
    for i, a in enumerate(off):
        dd[i,i] = (plus[i]+minus[i]-2*g)/step**2
        for j, b in enumerate(off[:i]):
            dd[i,j] = dd[j,i] = (at(q+a+b)-at(q+a-b)-at(q-a+b)+at(q-a-b))/(4*step**2)
    inv = np.linalg.inv(g)
    l = .5*(d.transpose(2,0,1)+d.transpose(2,1,0)-d)
    dl = .5*(dd.transpose(0,3,1,2)+dd.transpose(0,3,2,1)-dd)
    con = np.einsum("ae,ebd->abd", inv, l)
    dinv = -(inv @ d @ inv)
    dc = np.einsum("cae,ebd->cabd", dinv,l)+np.einsum("ae,cebd->cabd",inv,dl)
    tmp = dc.transpose(1,2,0,3)+np.einsum("ace,edb->abcd",con,con)
    r = tmp-tmp.swapaxes(2,3)
    return g, con, np.einsum("ab,bcde->acde",g,r), np.einsum("abad->bd",r)


def screen_tidal(r, ric, k, e):
    total = -np.einsum("ra,b,sc,d,abcd->rs", e,k,e,k,r)
    ricci = -.5*(k@ric@k)*np.eye(2)
    return total, ricci, total-ricci


def trace_beam(model, time, position, direction, affine_end, *, stencil=.003, rtol=1e-8):
    """Trace point-source Jacobi map D(0)=0, D'(0)=I; report accuracy, not capture."""
    if not np.isfinite(affine_end) or affine_end<=0:
        raise ValueError("Expected positive affine interval")
    q = np.r_[time, position]
    k, e = camera_basis(model.metric(time, position), direction)
    initial = np.r_[q, k, e.ravel(), [0.]*4, np.eye(2).ravel()]

    def evaluate(y):
        q, k, e, d, v = np.split(y, [4,8,16,20])
        e, d = e.reshape(2,4), d.reshape(2,2)
        g, con, curv, ric = geometry(model,q,stencil)
        t = screen_tidal(curv,ric,k,e)
        return (np.r_[k, -np.einsum("abc,b,c->a",con,k,k),
                      -np.einsum("abc,b,jc->ja",con,k,e).ravel(),
                      v, (t[0]@d).ravel()], t,
                [k@g@k, max(abs(e@g@k)), np.max(abs(e@g@e.T-np.eye(2))),
                 abs(np.trace(t[2])), np.max(abs(t[0]-t[0].T))])

    sol = solve_ivp(lambda s,y:evaluate(y)[0], (0,affine_end), initial,
                    t_eval=np.linspace(0,affine_end,33), rtol=rtol, atol=rtol*.01,
                    method="DOP853", max_step=affine_end/12)
    if not sol.success:
        raise RuntimeError(sol.message)
    rows = [evaluate(y) for y in sol.y.T]
    d = sol.y[16:20].T.reshape(-1,2,2)
    return dict(affine=sol.t, state=sol.y.T, jacobi=d, det=np.linalg.det(d),
                tidal=np.array([v[1] for v in rows]), defects=np.array([v[2] for v in rows]))
