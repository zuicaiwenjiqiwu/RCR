"""MAC projection and surface quadrature. SI lengths and times."""
import numpy as np
from scipy.fft import dctn, idctn
from numba import njit

SIZE = 1.6


def divergence(velocity, h):
    return sum(np.diff(v, axis=i) for i, v in enumerate(velocity)) / h


class Projection:
    def __init__(self, n):
        self.h = SIZE / n
        k = np.arange(n)
        xy = -4 * np.sin(np.pi*k/(2*n))**2
        z = -4 * np.sin(np.pi*(k+.5)/(2*n))**2
        self.inverse = self.h**2 / (xy[:, None, None]+xy[None, :, None]+z)

    def apply(self, velocity):
        # Free slip walls except the pressure outlet at z=SIZE.
        for i, v in enumerate(velocity):
            v.swapaxes(0, i)[0] = 0
            if i != 2:
                v.swapaxes(0, i)[-1] = 0
        rhs = divergence(velocity, self.h)
        p = dctn(rhs, axes=(0, 1), norm="ortho")
        p = dctn(p, type=4, axes=(2,), norm="ortho") * self.inverse
        p = idctn(p, type=4, axes=(2,), norm="ortho")
        p = idctn(p, axes=(0, 1), norm="ortho")
        for i, v in enumerate(velocity):
            v.swapaxes(0, i)[1:-1] -= np.diff(p, axis=i).swapaxes(0, i)/self.h
        velocity[2][:, :, -1] += 2*p[:, :, -1]/self.h
        return np.max(np.abs(rhs)), np.max(np.abs(divergence(velocity, self.h)))


@njit(cache=True)
def _splat(base, frac, weights, out):
    # Match the reference offset-major summation order without index arrays.
    for a,b,c in np.ndindex(2,2,2):
        for m in range(len(weights)):
            i,j,k = base[m,0]+a,base[m,1]+b,base[m,2]+c
            if 0<=i<out.shape[0] and 0<=j<out.shape[1] and 0<=k<out.shape[2]:
                x = frac[m,0] if a else 1.-frac[m,0]
                y = frac[m,1] if b else 1.-frac[m,1]
                z = frac[m,2] if c else 1.-frac[m,2]
                out[i,j,k] += weights[m]*(x*y*z)


def deposit(points, weights, n, axis=None):
    """Trilinear splat to centres or the faces normal to axis. Drop outside mass."""
    shape = np.full(3, n)
    q = points * (n/SIZE) - .5
    if axis is not None:
        shape[axis] += 1
        q[:, axis] += .5
    base = np.floor(q).astype(int)
    frac = q - base
    out = np.zeros(tuple(shape))
    if (len(points)>=20000 and frac.dtype==np.float64 and isinstance(weights,np.ndarray)
            and weights.shape==(len(points),) and weights.dtype==np.float64):
        _splat(base,frac,weights,out)
        return out
    for offset in np.ndindex(2, 2, 2):
        idx = base + offset
        keep = ((idx >= 0) & (idx < shape)).all(axis=1)
        w = weights * np.prod(np.where(offset, frac, 1-frac), axis=1)
        np.add.at(out, tuple(idx[keep].T), w[keep])
    return out


@njit(inline="always")
def sample(a, x, y, z):
    x = min(max(x, 0.), a.shape[0]-1.)
    y = min(max(y, 0.), a.shape[1]-1.)
    z = min(max(z, 0.), a.shape[2]-1.)
    i, j, k = min(int(x), a.shape[0]-2), min(int(y), a.shape[1]-2), min(int(z), a.shape[2]-2)
    x, y, z = x-i, y-j, z-k
    left = (1-y)*((1-z)*a[i,j,k]+z*a[i,j,k+1])+y*((1-z)*a[i,j+1,k]+z*a[i,j+1,k+1])
    right = (1-y)*((1-z)*a[i+1,j,k]+z*a[i+1,j,k+1])+y*((1-z)*a[i+1,j+1,k]+z*a[i+1,j+1,k+1])
    return (1-x)*left+x*right


@njit
def transport(a, u, v, w, scale, axis):
    out = np.empty_like(a)
    for i, j, k in np.ndindex(a.shape):
        x, y, z = i-.5*(axis==0), j-.5*(axis==1), k-.5*(axis==2)
        dx = scale*sample(u, x+.5, y, z)
        dy = scale*sample(v, x, y+.5, z)
        dz = scale*sample(w, x, y, z+.5)
        out[i,j,k] = 0 if axis < 0 and k-dz > a.shape[2]-.5 else sample(a, i-dx, j-dy, k-dz)
    return out
