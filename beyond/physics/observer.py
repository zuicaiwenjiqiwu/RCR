"""Equatorial timelike infall and parallel transport of the physical cabin."""
import math
import numpy as np
from .geometry import ETA, SOLAR_TIME, christoffel, geometry, horizons, radius, safety_radius, tides


def initial_state(a, r, E, L):
    """Launch on the ingoing branch; BL first integrals only used at r0 > r+."""
    d = r*r - 2*r + a*a
    P = E*(r*r+a*a)-a*L
    R = P*P-d*(r*r+(L-a*E)**2)
    if R < -1e-10:
        raise ValueError("Inaccessible initial event for E and Lz")
    ur = -math.sqrt(max(0.,R))/(r*r)
    ut = (a*(L-a*E) + (r*r+a*a)*P/d)/(r*r) + 2*r*ur/d
    upsi = (L-a*E + a*P/d)/(r*r) + a*ur/d
    rho = math.hypot(r,a)
    X = np.array([0.,rho,0.,0.])
    # x+iy=(r+ia) exp(i psi), initial psi=-atan(a/r).
    u = np.array([ut,r*ur/rho,rho*upsi-a*ur/rho,0.])
    g, _, _ = geometry(X,a)
    if ut<=0 or abs(u@g@u+1) > 1e-8:
        raise ValueError("Initial four-velocity is not future unit timelike")
    # Project inward and up first. Local right x up points opposite 'forward'.
    def project(v, *spatial):
        v = v + (v@g@u)*u
        for w in spatial:
            v -= (w@g@v)*w
        return v / math.sqrt(v@g@v)
    forward = project(np.array([0.,-1.,0.,0.]))
    up = project(np.array([0.,0.,0.,1.]),forward)
    right = project(np.array([0.,0.,1.,0.]),forward,up)
    return np.stack([X,u,right,up,forward])


def transport(Y,a):
    d = np.empty_like(Y)
    d[0] = Y[1]
    d[1:] = -np.einsum('ijk,j,ak->ai',christoffel(Y[0],a),Y[1],Y[1:])
    return d


def rk4(Y,a,h):
    k1 = transport(Y,a)
    k2 = transport(Y+.5*h*k1,a)
    k3 = transport(Y+.5*h*k2,a)
    k4 = transport(Y+h*k3,a)
    return Y+(h/6)*(k1+2*k2+2*k3+k4)


class Worldline:
    """Dense Hermite interpolation in proper time, independent of film time."""
    def __init__(self,spin,r0,energy,lz,r_end,mass_solar,step):
        a = spin
        self.spin, self.mass_solar = a, mass_solar
        self.r_plus, self.r_minus = horizons(a)
        if not all(map(math.isfinite,[r0,r_end,energy,lz,mass_solar,step])) or not (
                r0 > self.r_plus > r_end > safety_radius(a) and
                mass_solar>0 and 0<step<=.08 and energy>0):
            raise ValueError("Need r_start > r+ > r_end > r- + 0.12 and a positive mass & step")
        Y = initial_state(a,r0,energy,lz)
        series, times, derivs = [Y], [0.], [transport(Y,a)]
        r = r0
        self.tau_horizon = None
        for _ in range(100000):
            dt = step*min(r**1.5, r / max(1., abs(Y[1,0])))
            nxt = rk4(Y,a,dt)
            rn = radius(nxt[0],a)
            if not np.isfinite(rn) or rn >= r:
                raise ValueError("Trajectory has a turning point or does not plunge")
            if rn <= r_end:
                lo, hi = 0., dt
                for i in range(39):
                    mid = (lo+hi)/2
                    if radius(rk4(Y,a,mid)[0],a)>r_end:
                        lo = mid
                    else:
                        hi = mid
                dt = (lo+hi)/2
                nxt = rk4(Y,a,dt)
                rn = radius(nxt[0],a)
            series.append(nxt)
            times.append(times[-1]+dt)
            derivs.append(transport(nxt,a))
            if self.tau_horizon is None and rn<=self.r_plus:
                lo, hi = 0., dt
                for i in range(42):
                    mid = (lo+hi)/2
                    val = self._interpolate(Y,nxt,derivs[-2],derivs[-1],mid/dt,dt)
                    if radius(val[0],a) > self.r_plus:
                        lo = mid
                    else:
                        hi = mid
                self.tau_horizon = float(times[-2]+(lo+hi)/2)
            if rn <= r_end + 1e-11:
                break
            Y, r = nxt, rn
        else:
            raise ValueError("Worldline integration step budget exhausted")
        self.times = np.asarray(times)
        self.data = np.asarray(series)
        self.derivs = np.asarray(derivs)
        self.tau_end = self.end_tau = float(times[-1])
        self.horizon_tau = self.tau_horizon

    @staticmethod
    def _interpolate(y,z,dy,dz,p,dt):
        return y+(3-2*p)*p*p*(z-y)+dt*p*(1-p)*((1-p)*dy-p*dz)

    def sample(self,tau_M):
        if not 0 <= tau_M <= self.tau_end:
            raise ValueError("Proper time outside integrated worldline")
        i = max(0,int(np.searchsorted(self.times,tau_M))-1)
        dt = self.times[i+1]-self.times[i]
        Y = self._interpolate(self.data[i],self.data[i+1],self.derivs[i],self.derivs[i+1],
                              (tau_M-self.times[i])/dt,dt)
        X, F = Y[0], Y[1:]
        a = self.spin
        r = float(radius(X,a))
        g, _, _ = geometry(X,a)
        defect = float(np.max(np.abs(F@g@F.T-ETA)))
        if not defect < 1e-6 or F[0,0] <= 0:
            raise ArithmeticError("Frame lost orthonormality; reduce the worldline step")
        p = g@F[0]
        sec = self.mass_solar * SOLAR_TIME
        return dict(spin=float(a), mass_solar=float(self.mass_solar), position=X.tolist(),
                    four_velocity=F[0].tolist(), tetrad=F.tolist(), proper_time=float(tau_M),
                    proper_time_s=float(tau_M*sec), coordinate_time=float(X[0]),
                    radius=r, radial_coordinate=r, energy=float(-p[0]),
                    angular_momentum=float(X[1]*p[2]-X[2]*p[1]),
                    carter_constant=0.,  # exactly equatorial, p_theta=0
                    horizon_status='inside' if tau_M>=self.tau_horizon else 'outside',
                    time_to_horizon_s=float((self.tau_horizon-tau_M)*sec),
                    orthonormality_error=defect, **tides(X,F,a,self.mass_solar))


def solve_worldline(spin=.7,r0=8.,energy=1.,lz=.5,r_end=.8,mass_solar=4.3e6,step=.01):
    return Worldline(spin,r0,energy,lz,r_end,mass_solar,step)


def solve(config):
    d = dict(config)
    d['r0'] = d.pop('r_start',d.get('r0',8.))
    d['lz'] = d.pop('angular_momentum',d.get('lz',.5))
    return solve_worldline(**d)
