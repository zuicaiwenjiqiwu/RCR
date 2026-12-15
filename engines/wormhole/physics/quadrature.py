from functools import lru_cache
import numpy as np
from scipy.integrate import solve_ivp
from .types import OK, TRAPPED, UNRESOLVED
from .metrics import _dneg_r

@lru_cache(maxsize=20)
def _gauss(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return (x+1)/2, w/2


def _angles(x0, B, a, j, inward, turn, root, order):
    """Integrate in x=atan(|l|), so dl/R²=dx. Square endpoint variable.

    In the frame corotating along the ray the position follows a great
    circle with angle ψ. Add the separate azimuthal drag afterwards.
    Factoring the lower root avoids catastrophic cancellation near a turn.
    """
    u, w = _gauss(order)
    base = np.where(inward, root, x0)
    out = np.zeros((len(B), 2))
    for upper in (np.pi / 2, x0):
        length = upper - base
        if not length.any():
            continue
        h = length[:, None] * u**2
        c = np.cos(base[:, None] + h)
        b = B[:, None]
        q = a[:, None]
        U = 1-q*c**3
        f = U-b*c
        if turn.any():
            c0 = np.cos(base[turn, None])
            ct = c[turn]
            dc = 2*np.sin(base[turn, None]+h[turn]/2)*np.sin(h[turn]/2)
            f[turn] = dc*(b[turn]+q[turn]*(c0**2+c0*ct+ct**2))
        D = f*(U+b*c)
        weights = 2*length[:, None]*w*u/np.sqrt(np.where(D > 0., D, np.nan))
        weights[length == 0] = 0
        out[:, 0] += B * weights.sum(axis=1)
        out[:, 1] -= 2*j * (weights*c*U).sum(axis=1)
    return out


def _batch(x0, p, B, a, j, side, tol, max_order):
    # f=1-Bc-ac³, c=cos x. Find its outermost accessible root, if any.
    c0 = np.cos(x0)
    cmin = np.ones_like(B)
    neg = a < 0
    cmin[neg] = np.minimum(1., np.sqrt(-B[neg]/(3*a[neg])))
    fmin = 1-B*cmin-a*cmin**3
    inward = side*p < 0.
    trapped = (fmin <= 0) & (c0 > cmin + 1e-13)
    critical = ((abs(fmin) <= 2e-14) & (inward | (c0 >= cmin)))
    turn = inward & (fmin < 0) & ~trapped & ~critical
    root = np.zeros_like(B)
    if turn.any():
        hi = cmin[turn].copy()
        lo = np.full_like(hi, c0)
        b, q = B[turn], a[turn]
        for _ in range(53):
            c = (hi+lo)*.5
            positive = 1-c*(b+q*c*c) > 0.
            lo = np.where(positive, c, lo)
            hi = np.where(positive, hi, c)
        root[turn] = np.minimum(x0, np.arccos(lo))
    status = np.where(trapped | critical, TRAPPED, UNRESOLVED).astype('i1')
    universe = (side*np.where(inward & ~turn, -1, 1)).astype('i1')
    out = np.zeros((len(B), 2))
    steps = np.zeros(len(B), dtype=np.int32)
    change = np.full(len(B), np.inf)
    active = np.flatnonzero(status == UNRESOLVED)
    order = 12
    while len(active) and order <= max_order:
        val = _angles(x0, B[active], a[active], j, inward[active],
                      turn[active], root[active], order)
        if order > 12:
            change[active] = abs(val-out[active]).sum(axis=1)
        out[active] = val
        steps[active] = order
        accepted = change[active] < tol
        status[active[accepted]] = OK
        active = active[~accepted]
        order *= 2
    return universe, status, out, steps, change


def _sky(angles, B, y, z):
    psi, drag = angles.T
    ratio = np.sin(psi)/np.where(B == 0, 1., B)
    x, y, z = np.cos(psi), y*ratio, z*ratio
    c, s = np.cos(drag), np.sin(drag)
    return np.column_stack((c*x-s*y, s*x+c*y, z))


def _scalar(l, p, B, a, spin, tol, limit=60.):
    """Independent signed Hamiltonian ODE in σ, dσ=−dλ/R², E=1.

    No turn root finder. Compact x stays signed, dx/dσ=p (past).
    Separate escape events at x=±π/2. Drift is measured along the path.
    """
    def rhs(t, y):
        x, pr, phi = y
        c = np.cos(x)
        U = 1-a*c**3
        return [pr, np.sin(x)*c*(B*B+3*a*c*U), -2*spin*c*U]

    def end(t, y):
        return np.pi/2-abs(y[0])
    end.terminal = True
    sol = solve_ivp(rhs, (0., limit), (np.arctan(l), p, 0.), method='DOP853',
                    events=end, rtol=tol, atol=tol*.1, max_step=.35)
    c = np.cos(sol.y[0])
    U = 1-a*c**3
    err = np.max(abs(sol.y[1]**2+(B*c)**2-U**2)/(U**2))
    return (int(np.sign(sol.y[0, -1])) if sol.status == 1 else 0,
            [B*sol.t[-1], sol.y[2, -1]], sol.nfev, err)



def _dneg_batch(l, p, B, half_length, M, tol, max_order):
    """Integrate the cylindrical interior exactly and the exterior numerically."""
    side = 1 if l >= 0 else -1
    inward = side*p < 0
    turn = inward & (B > 1)
    critical = (np.abs(B-1) <= 2e-14) & (inward | (abs(l) <= half_length))
    status = np.where(critical, TRAPPED, UNRESOLVED).astype('i1')
    universe = (side*np.where(inward & ~turn, -1, 1)).astype('i1')
    z0 = max(abs(l)-half_length, 0.)
    x0 = np.arctan(z0)
    root = np.zeros_like(B)
    if turn.any():
        b = B[turn]
        lo, hi = np.zeros_like(b), np.full_like(b, z0)
        for _ in range(55):
            mid = (lo+hi)/2
            lower = _dneg_r(mid, M) < b
            lo = np.where(lower, mid, lo)
            hi = np.where(lower, hi, mid)
        root[turn] = np.arctan(hi)
    base = np.where(inward, root, x0)
    inside = np.zeros_like(B)
    transit = (B < 1) & ~critical
    path = half_length-np.where(inward, -1, 1)*min(abs(l), half_length)
    inside[transit] = (path[transit]*B[transit] /
                       np.sqrt(1-B[transit]**2))
    angle = np.zeros((len(B), 2))
    steps = np.zeros(len(B), np.int32)
    delta = np.full(len(B), np.inf)
    active = np.flatnonzero(status == UNRESOLVED)
    order = 12
    while len(active) and order <= max_order:
        u, w = _gauss(order)
        # sin² grid clusters at turning point and at logarithmic far-field tail.
        t = np.sin(np.pi/2*u)**2
        weight = (np.pi/2)*np.sin(np.pi*u)*w
        start, b = base[active, None], B[active, None]
        new = inside[active].copy()
        for end in (np.pi/2, x0):
            dx = end-start
            z = np.tan(start+dx*t)
            r = _dneg_r(z, M)
            # r²*sqrt(1-b²/r²) = r*sqrt((r-b)(r+b))
            with np.errstate(invalid='ignore', divide='ignore'):
                val = (1+z*z)*b / (r*np.sqrt((r-b)*(r+b)))
                new += np.where(dx[:,0] == 0, 0., (val*weight).sum(axis=1)*dx[:,0])
        if order > 12:
            delta[active] = abs(new-angle[active, 0])
        angle[active, 0] = new
        steps[active] = order
        accepted = delta[active] < tol
        status[active[accepted]] = OK
        active = active[~accepted]
        order *= 2
    return universe, status, angle, steps, delta


def _dneg_ref(l, p, B, half_length, M, tol):
    """Scalar, signed ODE in x=atan(l), past-directed dσ=−dλ/(1+l²)."""
    def rhs(t, y):
        ell = np.tan(y[0])
        z = max(abs(ell)-half_length, 0.)
        r = _dneg_r(z, M)
        dr = np.sign(ell)*2/np.pi*np.arctan(2*z/(np.pi*M))
        return y[1], B*B*dr*(1+ell*ell)/r**3, B*(1+ell*ell)/r**2

    def end(t, y):
        return np.pi/2-abs(y[0])
    end.terminal = True
    sol = solve_ivp(rhs, (0., 200), (np.arctan(l), p, 0.), method='DOP853',
                    events=end, rtol=tol, atol=tol*.1, max_step=.2)
    r = _dneg_r(np.maximum(abs(np.tan(sol.y[0]))-half_length, 0.), M)
    error = np.max(abs(sol.y[1]**2+(B/r)**2-1))
    return (int(np.sign(sol.y[0, -1])) if sol.status == 1 else 0,
            [sol.y[2, -1], 0.], sol.nfev, error)
