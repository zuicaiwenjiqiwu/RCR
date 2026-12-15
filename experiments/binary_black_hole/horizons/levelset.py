"""Independent Cartesian first-order backward null level-set control."""
import numpy as np
from scipy.interpolate import RegularGridInterpolator


def evolve(metric, orbit, stop, n=40, extent=4., start=None, cfl=.35):
    """Solve F_tau + beta.grad(F) - alpha |grad(F)|_gamma = 0, tau=-t.

    Lax–Friedrichs spatial flux, explicit Euler; no reinitialization,
    boundary copying. Even grids avoid the z=0 Kerr coordinate disk.
    """
    start = orbit.common+5 if start is None else start
    if not (n>=10 and n%2==0 and start>stop and extent>0 and 0<cfl<1):
        raise ValueError("even grid and valid time/extent/CFL required")
    nodes = np.linspace(-extent,extent,n)
    dx = nodes[1]-nodes[0]
    x = np.stack(np.meshgrid(nodes,nodes,nodes,indexing="ij"),axis=-1)
    a = orbit.mf*orbit.chi
    rp = orbit.mf+np.sqrt(orbit.mf**2-a*a)
    axes = np.sqrt([rp*rp+a*a,rp*rp+a*a,rp*rp])
    f = np.linalg.norm(x/axes,axis=-1)-1
    interior = x[1:-1,1:-1,1:-1]
    stationary = None
    t = start
    steps = 0
    issue = None
    try:
        while t>stop+1e-13:
            if stationary is None or t < orbit.common+3:
                g = metric(t,interior)
                inv = np.linalg.inv(g[...,1:,1:])
                beta = (inv@g[...,1:,0,None])[...,0]
                alpha = np.sqrt(-g[...,0,0]+np.sum(beta*g[...,1:,0],axis=-1))
                speed = np.max(abs(beta)+alpha[...,None]*np.sqrt(
                    np.diagonal(inv,axis1=-2,axis2=-1)),axis=(0,1,2))
                if not np.isfinite(speed).all():
                    raise ValueError("nonfinite CFL bound")
                if t>=orbit.common+3:
                    stationary = (inv,beta,alpha,speed)
            else:
                inv,beta,alpha,speed = stationary
            h = min(cfl*dx/speed.sum(),t-stop)
            if t>orbit.common+3 and t-h<orbit.common+3:
                h = t-(orbit.common+3)
            center = f[1:-1,1:-1,1:-1]
            plus = np.stack([f[2:,1:-1,1:-1],f[1:-1,2:,1:-1],f[1:-1,1:-1,2:]],axis=-1)
            minus = np.stack([f[:-2,1:-1,1:-1],f[1:-1,:-2,1:-1],f[1:-1,1:-1,:-2]],axis=-1)
            df = (plus-minus)/(2*dx)
            norm2 = np.einsum("...i,...ij,...j->...",df,inv,df)
            ham = np.sum(beta*df,axis=-1)-alpha*np.sqrt(np.maximum(norm2,0.))
            dissip = np.sum((plus+minus-2*center[...,None])*speed,axis=-1)/(2*dx)
            f = np.pad(center+h*(dissip-ham),1,mode="edge")
            if not np.isfinite(f).all():
                raise ValueError("nonfinite level set")
            t -= h
            steps += 1
    except (FloatingPointError,ValueError,np.linalg.LinAlgError) as exc:
        issue = str(exc)
    return dict(n=n,extent=extent,dx=float(dx),cfl=cfl,steps=steps,
                last_t=float(t),issue=issue, field_min=float(f.min()),
                field_max=float(f.max())),nodes,f


def compare(nodes, f, positions):
    """Find radial zeroes in natively sampled coordinate directions.

    No nearest-stationary-radius inference: rays with ambiguous radial zero
    count are explicitly not compared.
    """
    radii = np.linalg.norm(positions,axis=1)
    directions = positions/radii[:,None]
    rs = np.linspace(0.,.9*nodes[-1],256)
    vals = RegularGridInterpolator((nodes,)*3,f)(rs[:,None,None]*directions[None])
    signs = vals < 0
    crosses = signs[:-1]!=signs[1:]
    idx = np.flatnonzero(crosses.sum(axis=0)==1)
    if not len(idx):
        return dict(compared=0,unresolved=len(radii),rms=None,peak=None)
    k = crosses[:,idx].argmax(axis=0)
    root = rs[k]-(rs[k+1]-rs[k])*vals[k,idx]/(vals[k+1,idx]-vals[k,idx])
    error = root-radii[idx]
    return dict(compared=len(idx),unresolved=len(radii)-len(idx),
                rms=float(np.sqrt(np.mean(error**2))),peak=float(abs(error).max()))
