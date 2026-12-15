import numpy as np

def tetrad(l, spin=0., beta=0., *, radius=None):
    """Rows are boosted basis in (t,l,θ,φ). beta is ZAMO 3-velocity."""
    r = np.hypot(l, 1.) if radius is None else radius
    b = np.asarray(beta, dtype=float)
    if b.ndim == 0:
        b = np.array([float(b), 0., 0.])
    if b.shape != (3,) or not np.isfinite(b).all() or b @ b >= 1:
        raise ValueError("expected finite subluminal radial or 3-vector beta")
    gamma = 1 / np.sqrt(1 - b @ b)
    boost = np.eye(4)
    boost[0, 0] = gamma
    boost[0, 1:] = boost[1:, 0] = gamma * b
    boost[1:, 1:] += gamma**2 / (gamma+1) * np.outer(b, b)
    return boost @ np.array([[1., 0., 0., 2*spin/r**3], [0., 1., 0., 0.],
                             [0., 0., 0., 1/r], [0., 0., -1/r, 0.]])


def _launch(n, l, j, beta, r):
    frame = tetrad(l, j, beta, radius=r)
    k = frame[0] - n @ frame[1:]
    w = 2*j/r**3
    L = r*r*(k[:, 3] - w*k[:, 0])
    E = k[:, 0] + w*L
    if np.any(E <= 0):
        raise ValueError("nonpositive Killing energy: launch outside supported domain")
    # p, y and z are *past* spatial momentum components, scaled by E.
    p, y, z = -k[:, 1]/E, -L/E, r*r*k[:, 2]/E
    B = np.hypot(y, z)
    a = -2*j*y
    U = 1-a/r**3
    err = abs(p*p+(B/r)**2-U*U) / (U*U)
    return p, y, z, B, a, 1/E, err
