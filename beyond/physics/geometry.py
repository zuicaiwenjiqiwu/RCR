"""Cartesian ingoing Kerr–Schild geometry, (-+++), G=M=c=1.

Positions are (T,x,y,z), a is dimensionless angular momentum. All public
tensors use coordinate components, not a Euclidean spatial approximation.
"""
import math
import numpy as np

ETA = np.diag([-1., 1., 1., 1.])
SOLAR_TIME = 4.925490947641267e-6  # GM_sun / c^3, seconds


def horizons(a):
    if not np.isfinite(a) or abs(a) >= 1:
        raise ValueError("Only subextremal Kerr is supported")
    b = math.sqrt(1.-a*a)
    return 1.+b, 1.-b


def safety_radius(a):
    return horizons(a)[1] + 0.12


def radius(x, a):
    """Positive oblate radius; analytic continuation for complex-step tests."""
    x, y, z = x[-3:]
    s = x*x + y*y + z*z - a*a
    return np.sqrt((s + np.sqrt(s*s + 4*a*a*z*z)) / 2)


def geometry(X, a):
    """Return g, inverse g and dg[coordinate,i,j] using analytic gradients."""
    x, y, z = X[-3:]
    r = radius(X, a)
    if not np.isfinite(r) or r.real <= 0:
        raise ValueError("Kerr ring/disk is not part of the coordinate domain")
    q = r*r + a*a
    d = r**4 + a*a*z*z
    h = r**3/d
    l = np.array([1., (r*x + a*y)/q, (r*y - a*x)/q, z/r])
    ul = ETA @ l
    g = ETA + 2*h*np.outer(l,l)
    inv = ETA - 2*h*np.outer(ul,ul)
    dr = np.array([0.,r*x,r*y,r*z+a*a*z/r]) / (2*r*r-x*x-y*y-z*z+a*a)
    ex, ey, ez = np.eye(4)[1:]
    dh = h*(3*dr/r - (4*r**3*dr + 2*a*a*z*ez)/d)
    dl = np.stack([np.zeros_like(dr),
                   ((x-2*r*l[1])*dr + r*ex+a*ey)/q,
                   ((y-2*r*l[2])*dr + r*ey-a*ex)/q,
                   (ez-l[3]*dr)/r], axis=1)
    v = dl[:,:,None]*l[None,None,:]
    dg = 2*(dh[:,None,None]*np.outer(l,l) + h*(v+v.swapaxes(1,2)))
    return g, inv, dg


def christoffel(X, a):
    """Gamma[upper,lower,lower]."""
    _, inv, dg = geometry(X, a)
    return .5*np.einsum('il,ljk->ijk', inv,
                         dg.transpose(1,0,2)+dg.transpose(1,2,0)-dg)


def riemann(X, a):
    """R^i_jkl by complex-step differentiation (no subtractive cancellation)."""
    h = 1.e-24
    G = christoffel(X,a)
    deriv = np.stack([christoffel(np.asarray(X)+1j*h*v,a).imag/h for v in np.eye(4)])
    tmp = deriv.transpose(1,3,0,2) + np.einsum('ikm,mlj->ijkl',G,G)
    return tmp - tmp.swapaxes(2,3)


def tides(X, F, a, mass_solar):
    """Return electric curvature and principal axes in the transported frame.

    Relative acceleration in m/s² is -electric_s2 @ separation_in_metres.
    Eigenvectors are columns, spatial components (right, up, forward).
    """
    g, _, _ = geometry(X,a)
    u, e = F[0], F[1:]
    R = riemann(X,a)
    E = np.einsum('mi,ijkl,j,nk,l->mn', e@g,R,u,e,u)
    E = (E+E.T)/(2*(mass_solar*SOLAR_TIME)**2)
    vals, vecs = np.linalg.eigh(E)
    return dict(tidal_gradient_s2=float(np.max(np.abs(vals))),
                electric_s2=E.tolist(), tidal_eigenvalues_s2=vals.tolist(),
                tidal_axes=vecs.tolist())


def relative_acceleration(state, separation_m):
    return -np.asarray(state["electric_s2"]) @ np.asarray(separation_m, dtype=float)
