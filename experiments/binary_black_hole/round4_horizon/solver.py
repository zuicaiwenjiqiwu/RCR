"""E30 backward null-surface evolution on a uniform Cartesian grid.

Hamilton-Jacobi WENO5, local Lax-Friedrichs flux, SSP-RK3 in tau=-t.
F<0 denotes the seed interior. This diagnostic is not a capture classifier.
"""
import numpy as np
from scipy.ndimage import label


def weno(a, b, c, d, e):
    """Left-biased derivative from five cell slopes (Jiang-Shu weights)."""
    eps = 1e-12
    u = .1 / (eps + (13/12)*(a-2*b+c)**2 + .25*(a-4*b+3*c)**2)**2
    v = .6 / (eps + (13/12)*(b-2*c+d)**2 + .25*(b-d)**2)**2
    w = .3 / (eps + (13/12)*(c-2*d+e)**2 + .25*(3*c-4*d+e)**2)**2
    return (u*(2*a-7*b+11*c) + v*(-b+5*c+2*d) + w*(2*c+5*d-e))/(6*(u+v+w))


def slopes(f, dx, axis):
    """Continue the outermost slope into three ghost cells, no wraparound."""
    g = np.moveaxis(f, axis, 0)
    d = np.diff(g, axis=0)/dx
    d = np.pad(d, ((3, 3), (0, 0), (0, 0)), mode='edge')
    a, b, c, e, h, k = [d[i:i+len(g)] for i in range(6)]
    return (np.moveaxis(weno(a, b, c, e, h), 0, axis),
            np.moveaxis(weno(k, h, e, c, b), 0, axis))


def coefficients(g):
    gamma = g[..., 1:, 1:]
    inv = np.linalg.inv(gamma)
    shift = (inv @ g[..., 1:, 0, None])[..., 0]
    lapse2 = (shift*g[..., 1:, 0]).sum(-1)-g[..., 0, 0]
    if not np.all(lapse2 > 0) or not np.isfinite(inv).all():
        raise ValueError("invalid ADM decomposition")
    alpha = np.sqrt(lapse2)
    speed = abs(shift) + alpha[..., None]*np.sqrt(inv.diagonal(axis1=-2, axis2=-1))
    bound = float(speed.sum(-1).max())
    if not np.isfinite(bound) or bound <= 0:
        raise ValueError("invalid CFL bound")
    return inv, shift, alpha, speed, bound


def rhs(f, dx, adm):
    inv, shift, alpha, speed, _ = adm
    cost = np.zeros_like(f)
    grad = np.empty(f.shape+(3,))
    for i in range(3):
        left, right = slopes(f, dx, i)
        grad[..., i] = .5*(left+right)
        cost += .5*speed[..., i]*(right-left) - shift[..., i]*grad[..., i]
    norm2 = np.einsum('...i,...ij,...j->...', grad, inv, grad)
    return cost + alpha*np.sqrt(np.maximum(norm2, 0.))


def redistance(f, dx, iterations=4):
    """Partial Godunov relaxation. Freeze both endpoints of cut grid edges.

    Lock signs elsewhere as well; no discrete sign flip or shift of linear
    edge crossings is allowed. Not an exact global distance transform.
    """
    fixed = f == 0
    for axis in range(3):
        p, q = (np.moveaxis(v, axis, 0) for v in (f, fixed))
        cut = p[1:]*p[:-1] <= 0
        q[1:] |= cut
        q[:-1] |= cut
    sign = f / np.hypot(f, dx)
    for _ in range(iterations):
        norm2 = np.zeros_like(f)
        for i in range(3):
            d = np.diff(np.moveaxis(f, i, 0), axis=0)/dx
            d = np.moveaxis(np.pad(d, ((1, 1), (0, 0), (0, 0)), mode='edge'), 0, i)
            right = np.take(d, np.arange(1, f.shape[i]+1), axis=i)
            left = np.take(d, np.arange(f.shape[i]), axis=i)
            sg = np.sign(sign)
            norm2 += np.maximum(np.maximum(left*sg, -right*sg), 0.)**2
        trial = f + .25*dx*sign*(1-np.sqrt(norm2))
        f = np.where(fixed | (trial*sign <= 0), f, trial)
    return f


def diagnostics(f):
    if not np.isfinite(f).all():
        raise ValueError("nonfinite level set")
    mask, n = label(f < 0)
    sizes = sorted(np.bincount(mask.ravel(), minlength=n+1)[1:].tolist(), reverse=True)
    _, n26 = label(f < 0, np.ones((3, 3, 3), dtype=int))
    boundary = min(float(np.take(f, [0, -1], axis=i).min()) for i in range(3))
    return dict(minimum=float(f.min()), boundary_min=boundary,
                interior_sizes=sizes, components26=n26, closed_candidate=bool(n and boundary > 0))


def evolve(metric, orbit, targets, n, extent=4., cfl=.68, reinit=0, seed_scale=1.):
    """Yield (report, coordinates, field) at strictly descending times."""
    t = float(orbit.common+5)
    targets = list(targets)
    if not (isinstance(n, int) and n >= 10 and n%2 == 0 and 0 < cfl < 1
            and 0 < extent < np.inf and 0 < seed_scale < np.inf
            and isinstance(reinit, int) and reinit >= 0 and targets
            and np.isfinite(targets).all() and np.all(np.diff([t]+targets) < 0)):
        raise ValueError("check even grid, domain, CFL, reinitialization and times")
    axis = np.linspace(-extent, extent, n)
    dx = axis[1]-axis[0]
    x = np.stack(np.meshgrid(axis, axis, axis, indexing='ij'), axis=-1)
    a = orbit.mf*orbit.chi
    rp = orbit.mf + np.sqrt(orbit.mf**2-a*a)
    axes = np.sqrt([rp*rp+a*a, rp*rp+a*a, rp*rp])
    f = rp*(np.linalg.norm(x/axes, axis=-1)-seed_scale)
    if not diagnostics(f)['closed_candidate']:
        raise ValueError("unresolved or clipped terminal seed")
    current = coefficients(metric(t, x))
    steps = 0
    peak = 0.
    for target in targets:
        while t > target + 1e-12:
            h = min(cfl*dx/current[-1], t-target)
            # Compute a true nonautonomous RK stage, not a frozen-time sweep.
            while True:
                end = coefficients(metric(t-h, x))
                mid = coefficients(metric(t-h/2, x))
                local = h*max(current[-1], mid[-1], end[-1])/dx
                if local <= cfl*(1+1e-12):
                    break
                h *= .98*cfl/local
            peak = max(peak, float(local))
            y = f+h*rhs(f, dx, current)
            z = .75*f+.25*(y+h*rhs(y, dx, end))
            f = (f+2*(z+h*rhs(z, dx, mid)))/3
            current, t, steps = end, t-h, steps+1
            if reinit and steps % reinit == 0:
                f = redistance(f, dx)
            if not np.isfinite(f).all():
                raise ValueError("nonfinite level set")
        yield dict(n=n, extent=extent, dx=float(dx), t=target, steps=steps,
                   cfl=cfl, peak_cfl=peak, reinit=reinit, seed_scale=seed_scale,
                   **diagnostics(f)), axis, f
