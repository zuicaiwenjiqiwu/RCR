"""Independent 4D Ricci calculation and Gauss-Codazzi projections."""
import numpy as np

E = np.einsum


def ricci(g, d, dd):
    # d[n,a,i,j] = partial_a g_ij. Differentiate both inverse and connection.
    inv = np.linalg.inv(g)
    dinv = -E('nia,nkab,nbj->nkij', inv, d, inv, optimize=True)
    lower = .5*(d.transpose(0, 3, 1, 2) + d.transpose(0, 3, 2, 1) - d)
    dlower = .5*(dd.transpose(0, 1, 4, 2, 3) + dd.transpose(0, 1, 4, 3, 2) - dd)
    conn = E('nab,nbij->naij', inv, lower)
    dc = E('nkab,nbij->nkaij', dinv, lower) + E('nab,nkbij->nkaij', inv, dlower)
    return (E('naaij->nij', dc) - E('njaia->nij', dc)
            + E('naab,nbij->nij', conn, conn) - E('najb,nbia->nij', conn, conn))


def fields(model, t, points, h):
    """Return valid-stencil mask and H, |momentum|, 4-Ricci, +x null speed."""
    g = model.raw(t, points)
    ok = np.linalg.det(g) < 0
    d = np.empty((len(g), 4, 4, 4))
    dd = np.empty((len(g), 4, 4, 4, 4))

    def sample(offset):
        v = model.raw(t+offset[0], points+offset[1:])
        ok[:] &= np.linalg.det(v) < 0
        return v

    axes = h*np.eye(4)
    for a, u in enumerate(axes):
        plus, minus = sample(u), sample(-u)
        d[:, a] = (plus-minus)/(2*h)
        dd[:, a, a] = (plus+minus-2*g)/h**2
        for b, v in enumerate(axes[:a]):
            cross = (sample(u+v)-sample(u-v)-sample(v-u)+sample(-u-v))/(4*h*h)
            dd[:, a, b] = dd[:, b, a] = cross
    g = g[ok]
    inv = np.linalg.inv(g)
    r = ricci(g, d[ok], dd[ok])
    scalar = E('nij,nij->n', inv, r)
    normal = -inv[:, :, 0]/np.sqrt(-inv[:, :1, 0])
    rn = E('nij,nj->ni', r, normal)
    ham = 2*E('ni,ni->n', rn, normal)+scalar
    spatial = np.linalg.inv(g[:, 1:, 1:])
    mom = np.sqrt(E('ni,nij,nj->n', rn[:, 1:], spatial, rn[:, 1:]))
    # Outgoing characteristic speed normal to x=constant surfaces.
    speed = (normal[:, 1]+np.sqrt(spatial[:, 0, 0]))/normal[:, 0]
    out = np.zeros((len(points), 4))
    out[ok] = np.column_stack((ham, mom, scalar, speed))
    if not np.isfinite(out).all():
        raise ArithmeticError("nonfinite curvature")
    return ok, out
