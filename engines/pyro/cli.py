"""Run the CPU flame model on a prescribed moving quadrature."""
import argparse
import csv
from pathlib import Path

import numpy as np

from .physics import SIZE, Projection, deposit, transport
from .physics.detail import confine, guide, maccormack


def source_data(path, duration):
    if path is None:
        return (np.array([0.,duration]), np.array([[[.8,.8,.2]]]*2),
                np.ones((2,1)), np.array([[[0.,0.,1.]]]*2))
    with np.load(path) as data:
        t,p,w,d = (data[k].astype(float) for k in ('times','points','weights','tangent'))
        grouped = 'group_ends' in data or 'group_gain' in data
        if grouped:
            if not {'group_ends','group_gain'}.issubset(data.files):
                raise ValueError("Expected both group_ends and group_gain")
            ends,gain = data['group_ends'],data['group_gain'].astype(float)
    if (t.ndim != 1 or len(t)<2 or t[0]!=0 or np.any(np.diff(t)<=0) or t[-1]<duration
            or w.ndim!=2 or len(w)!=len(t) or p.shape!=w.shape+(3,) or d.shape!=p.shape
            or not all(np.isfinite(a).all() for a in (t,p,w,d))
            or np.any(w<0) or not np.allclose(w.sum(1),1)
            or not np.allclose(np.linalg.norm(d,axis=-1),1)):
        raise ValueError("Invalid source arrays or time coverage")
    if grouped:
        if (ends.ndim!=1 or not len(ends) or ends.dtype.kind not in 'iu'
                or ends[-1]!=w.shape[1] or ends[0]<=0 or np.any(ends[1:]<=ends[:-1])
                or gain.shape!=(len(t),len(ends)) or np.any(gain<0) or not np.isfinite(gain).all()):
            raise ValueError("Invalid source groups or gains")
        groups = tuple(slice(int(start),int(end)) for start,end in zip([0,*ends[:-1]],ends))
        if any(np.any(w[:,g].sum(1)<=0) for g in groups):
            raise ValueError("Every group needs positive quadrature mass")
        return t,p,w,d,groups,gain
    return t,p,w,d


def interpolate(data, t, jet):
    times,p,w,d = data[:4]
    i = min(len(times)-2, np.searchsorted(times,t,side='right')-1)
    step = times[i+1]-times[i]
    f = (t-times[i])/step
    def blend(a):
        return (1-f)*a[i]+f*a[i+1]
    points = blend(p)
    # Deterministic mottling of the source flux. Preserve total supply.
    x,y,z = points.T
    weights = blend(w)*np.exp(.85*np.sin(39*x+17*z+8*t)*np.cos(43*y-6*t)
                              +.55*np.cos(29*y+23*z-12*t))
    if len(data)==4:
        weights = weights/weights.sum()
    else:
        # Normalize after mottling so switching one source never feeds another.
        for group,amount in zip(data[4],blend(data[5])):
            weights[group] *= amount/weights[group].sum()
    target = (p[i+1]-p[i])/step+jet*blend(d)
    return points,weights,target


def inject(data, t, jet, rate, dt, fuel, velocity, h, guidance=0.):
    n = len(fuel)
    points, weights, target = interpolate(data,t,jet)
    grid = deposit(points,weights,n)
    fuel += rate*dt/h**3*grid
    for i,v in enumerate(velocity):
        # Average deposited momentum and mass to faces before taking their ratio.
        mass = grid.swapaxes(i,0)
        momentum = deposit(points,weights*target[:,i],n).swapaxes(i,0)
        total = mass[1:]+mass[:-1]
        mask = total>1.e-14
        desired = (momentum[1:]+momentum[:-1])[mask]/total[mask]
        face = v.swapaxes(i,0)[1:-1]
        response = -np.expm1(-dt/.045*np.minimum(1,total[mask]*.22/h**2))
        face[mask] += response*(desired-face[mask])
    if guidance:
        guide(velocity,points,weights,target,dt,guidance)
    return grid.sum()*rate*dt


def simulate(args):
    advect = maccormack if getattr(args,'advection','linear')=='maccormack' else transport
    confinement = getattr(args,'confinement',0.)
    guidance = getattr(args,'guidance',0.)
    n = args.resolution
    h = SIZE/n
    data = source_data(args.source,args.frames/args.fps)
    speed_bound = np.max(np.abs(np.diff(data[1],axis=0))/np.diff(data[0])[:,None,None])+abs(args.jet)
    projection = Projection(n)
    fuel = np.zeros((n,n,n))
    heat = np.zeros_like(fuel)
    velocity = [np.zeros(tuple(n+(j==i) for j in range(3))) for i in range(3)]
    folder = args.output/'fields'
    folder.mkdir(parents=True,exist_ok=True)
    t = 0.
    with (args.output/'metrics.csv').open('w',newline='') as fp:
        rows = csv.writer(fp)
        rows.writerow('time,steps,supply,fuel,heat,emission,height,div_before,div_after,vmax'.split(','))
        for frame in range(args.frames):
            end = (frame+1)/args.fps
            steps = 0
            supply = before = after = 0.
            while end-t > 1.e-12:
                active = t < args.cutoff
                vmax = max(np.max(np.abs(v)) for v in velocity)
                dt = min(end-t,1/(args.fps*args.substeps),
                         args.cfl*h/max(.01,vmax,speed_bound if active else 0.),
                         args.cutoff-t if active else end-t)
                if dt<=0 or steps>=1000:
                    raise RuntimeError("Time integration stalled")
                fuel,heat = [advect(a,*velocity,dt/h,-1) for a in (fuel,heat)]
                velocity = [advect(a,*velocity,dt/h,i) for i,a in enumerate(velocity)]
                if active:
                    supply += inject(data,t+.5*dt,args.jet,args.rate,dt,fuel,velocity,h,guidance)
                burnt = fuel*(-np.expm1(-dt*9))
                fuel -= burnt
                heat = heat*np.exp(-dt*4.8)+burnt
                velocity[2][:,:,1:-1] += 4*dt*(heat[:,:,1:]+heat[:,:,:-1])
                if confinement:
                    confine(*velocity,h,dt,confinement)
                pre, post = projection.apply(velocity)
                if not np.isfinite(post+pre):
                    raise FloatingPointError("Nonfinite flow")
                before,after = max(before,pre),max(after,post)
                t += dt
                steps += 1
            emission = heat**1.45*(.32+fuel)
            if not np.isfinite(emission).all():
                raise FloatingPointError("Nonfinite emission")
            height = h*np.dot(emission.sum((0,1)),np.arange(n)+.5)/max(emission.sum(),1.e-30)
            rows.writerow([end,steps,supply,fuel.sum()*h**3,heat.sum()*h**3,
                           emission.sum()*h**3,height,before,after,max(np.max(np.abs(v)) for v in velocity)])
            fp.flush()
            np.savez(folder/f'{frame:04}.npz',time=end,h=h,fuel=fuel,heat=heat,emission=emission,
                     u=velocity[0],v=velocity[1],w=velocity[2])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--source',type=Path)
    parser.add_argument('--advection',choices=('linear','maccormack'),default='linear')
    parser.add_argument('--confinement',type=float,default=0.)
    parser.add_argument('--guidance',type=float,default=0.)
    for key in ('resolution','frames','fps','substeps','jet','cutoff','rate','cfl'):
        parser.add_argument('--'+key,type=int if key in ('resolution','frames','fps','substeps') else float,required=True)
    args = parser.parse_args()
    if (args.resolution<4 or min(args.frames,args.fps,args.substeps)<1 or min(args.cutoff,args.rate)<0
            or min(args.confinement,args.guidance)<0 or not 0<args.cfl<=1
            or not np.isfinite([args.jet,args.cutoff,args.rate,args.guidance,args.confinement]).all()):
        parser.error('Invalid dimensions, time or source settings')
    from scipy.fft import set_workers
    with set_workers(8 if args.resolution>=96 else 1):
        simulate(args)


if __name__ == '__main__':
    main()
