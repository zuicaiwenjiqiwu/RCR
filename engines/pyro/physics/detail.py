"""Optional bounded transport, confinement and compact velocity guides."""
import numpy as np
from numba import njit, prange
from scipy.ndimage import gaussian_filter

from . import SIZE, deposit, sample


@njit(inline='always')
def limited(a, x, y, z, value):
    i, j, k = int(x), int(y), int(z)
    low = high = a[i,j,k]
    for ii in range(i,i+2):
        for jj in range(j,j+2):
            for kk in range(k,k+2):
                low = min(low,a[ii,jj,kk])
                high = max(high,a[ii,jj,kk])
    return min(high,max(low,value))


@njit(parallel=True, cache=True)
def maccormack(a, u, v, w, scale, axis):
    """Forward and reverse traces share a frozen MAC velocity field."""
    nx,ny,nz = a.shape
    pred = np.empty_like(a)
    out = np.empty_like(a)
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                x,y,z = i-.5*(axis==0),j-.5*(axis==1),k-.5*(axis==2)
                dx = scale*sample(u,x+.5,y,z)
                dy = scale*sample(v,x,y+.5,z)
                dz = scale*sample(w,x,y,z+.5)
                pred[i,j,k] = 0 if axis<0 and k-dz>nz-.5 else sample(a,i-dx,j-dy,k-dz)
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                x,y,z = i-.5*(axis==0),j-.5*(axis==1),k-.5*(axis==2)
                dx = scale*sample(u,x+.5,y,z)
                dy = scale*sample(v,x,y+.5,z)
                dz = scale*sample(w,x,y,z+.5)
                val = pred[i,j,k]
                if (abs(dx)<=i<nx-1-abs(dx) and abs(dy)<=j<ny-1-abs(dy)
                        and abs(dz)<=k<nz-1-abs(dz)):
                    rev = sample(pred,i+dx,j+dy,k+dz)
                    val = limited(a,i-dx,j-dy,k-dz,val+.5*(a[i,j,k]-rev))
                out[i,j,k] = val
    return out


@njit(parallel=True, cache=True)
def confine(u,v,w,h,dt,strength):
    # Curl at cell centres from averaged face velocities.
    n = u.shape[1]
    curl = np.zeros((n,n,n,4))
    for i in prange(1,n-1):
        for j in range(1,n-1):
            for k in range(1,n-1):
                x = (w[i,j+1,k]+w[i,j+1,k+1]-w[i,j-1,k]-w[i,j-1,k+1]
                     -v[i,j,k+1]-v[i,j+1,k+1]+v[i,j,k-1]+v[i,j+1,k-1])/(4*h)
                y = (u[i,j,k+1]+u[i+1,j,k+1]-u[i,j,k-1]-u[i+1,j,k-1]
                     -w[i+1,j,k]-w[i+1,j,k+1]+w[i-1,j,k]+w[i-1,j,k+1])/(4*h)
                z = (v[i+1,j,k]+v[i+1,j+1,k]-v[i-1,j,k]-v[i-1,j+1,k]
                     -u[i,j+1,k]-u[i+1,j+1,k]+u[i,j-1,k]+u[i+1,j-1,k])/(4*h)
                curl[i,j,k,0] = x
                curl[i,j,k,1] = y
                curl[i,j,k,2] = z
                curl[i,j,k,3] = np.sqrt(x*x+y*y+z*z)
    # Only the magnitude is read from neighbours. Reuse components for impulses.
    for i in prange(2,n-2):
        for j in range(2,n-2):
            for k in range(2,n-2):
                a = curl[i+1,j,k,3]-curl[i-1,j,k,3]
                b = curl[i,j+1,k,3]-curl[i,j-1,k,3]
                c = curl[i,j,k+1,3]-curl[i,j,k-1,3]
                factor = dt*strength*h/max(1.e-12,np.sqrt(a*a+b*b+c*c))
                x,y,z = curl[i,j,k,0],curl[i,j,k,1],curl[i,j,k,2]
                curl[i,j,k,0] = factor*(b*z-c*y)
                curl[i,j,k,1] = factor*(c*x-a*z)
                curl[i,j,k,2] = factor*(a*y-b*x)
    for i in prange(2,n-1):
        for j in range(2,n-1):
            for k in range(2,n-1):
                if j<n-2 and k<n-2:
                    u[i,j,k] += .5*((curl[i-1,j,k,0] if i>2 else 0.)+(curl[i,j,k,0] if i<n-2 else 0.))
                if i<n-2 and k<n-2:
                    v[i,j,k] += .5*((curl[i,j-1,k,1] if j>2 else 0.)+(curl[i,j,k,1] if j<n-2 else 0.))
                if i<n-2 and j<n-2:
                    w[i,j,k] += .5*((curl[i,j,k-1,2] if k>2 else 0.)+(curl[i,j,k,2] if k<n-2 else 0.))


@njit(parallel=True, cache=True)
def relax(face,axis,mass,momentum,amount):
    n = face.shape[(axis+1)%3]
    ratio = mass.shape[0]/n
    for i in prange(face.shape[0]):
        for j in range(face.shape[1]):
            for k in range(face.shape[2]):
                x = (i+.5-.5*(axis==0))*ratio-.5
                y = (j+.5-.5*(axis==1))*ratio-.5
                z = (k+.5-.5*(axis==2))*ratio-.5
                weight = sample(mass,x,y,z)
                if weight>1.e-5:
                    target = sample(momentum,x,y,z)/weight
                    face[i,j,k] += -np.expm1(-amount*min(1.,weight))*(target-face[i,j,k])


def guide(velocity,points,weights,target,dt,strength):
    # A fixed physical bandwidth across simulation resolutions.
    n = 32
    def smooth(values):
        grid = deposit(points,values,n)
        return gaussian_filter(grid,1.,mode='constant',truncate=3.)*(.45*.125/(SIZE/n)**3)
    mass = smooth(weights)
    for i,face in enumerate(velocity):
        relax(face,i,mass,smooth(weights*target[:,i]),dt*strength)
