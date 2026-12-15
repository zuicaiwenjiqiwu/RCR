"""Planar 1.5PN inspiral matched to ET relative puncture coordinates."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

from ..datasets.extract import SHA

MASS = np.array([36., 29.]) / 65
SPIN = np.array([.31, -.46])
ETA = MASS.prod()
BETA = np.dot(113 * MASS**2 + 75 * ETA, SPIN) / 12
START, MATCH, END = 350., 450., 550.
EARLIEST = -1000.


def chirp(t, state):
    x, phase = state
    correction = 1 - (743/336 + 11*ETA/4)*x + (4*np.pi - BETA)*x**1.5
    return np.array([64*ETA/5 * x**5 * correction, x**1.5])


def blend(s):
    s = np.clip(s, 0., 1.)
    return s**3 * (10 + s*(-15 + 6*s))


class Orbit:
    def __init__(self, sample):
        with np.load(sample, allow_pickle=False) as data:
            if data["source"].item() != SHA:
                raise ValueError("Unknown simulation")
            track, horizon, self.psi4 = data["track"], data["horizon"], data["psi4"]
        for a, width in ((track, 5), (horizon, 4), (self.psi4, 3)):
            if (a.ndim != 2 or a.shape[1] != width or len(a) < 2
                    or not np.isfinite(a).all() or not np.all(np.diff(a[:, 0]) > 0)):
                raise ValueError("Invalid diagnostic grid")
        self.common = horizon[0, 0]
        self.mf = horizon[-1, 3]
        self.chi = horizon[-1, 2] / self.mf**2
        if not (0 < self.mf < 1 and abs(self.chi) < 1 and
                track[0, 0] <= START < END < self.common-8 < self.common+3 <= track[-1, 0]):
            raise ValueError("Invalid remnant or insufficient overlap")
        d = track[:, 1:3] - track[:, 3:5]
        polar = np.stack([np.linalg.norm(d, axis=1),
                          np.unwrap(np.arctan2(d[:, 1], d[:, 0]))], axis=1)
        self.nr = CubicSpline(track[:, 0], polar, extrapolate=False)
        radius, phase = self.nr(MATCH)
        omega = self.nr(MATCH, 1)[1]
        if not omega > 0:
            raise ValueError("Expected prograde orbit")
        x = omega**(2/3)
        self.offset = radius - 1/x
        self.pn = []
        for bound in (EARLIEST, END):
            sol = solve_ivp(chirp, (MATCH, bound), [x, phase], method="DOP853",
                            dense_output=True, rtol=1e-11, atol=1e-13)
            if not sol.success:
                raise RuntimeError(sol.message)
            self.pn.append(sol.sol)

    def pn_polar(self, t, derivative=False):
        if not EARLIEST <= t <= END:
            raise ValueError("Outside PN interval")
        x, phase = self.pn[int(t > MATCH)](t)
        if derivative:
            dx, omega = chirp(t, (x, phase))
            return np.array([-dx/x**2, omega])
        return np.array([1/x + self.offset, phase])

    def relative_state(self, t):
        if not EARLIEST <= t <= self.common+3:
            raise ValueError("Outside binary interval")
        if t <= START:
            r, phase = self.pn_polar(t)
            dr, omega = self.pn_polar(t, True)
        elif t >= END:
            r, phase = self.nr(t)
            dr, omega = self.nr(t, 1)
        else:
            s = (t-START)/(END-START)
            w = blend(s)
            dw = 30*s**2*(1-s)**2/(END-START)
            pn, nr = self.pn_polar(t), self.nr(t)
            r, phase = (1-w)*pn + w*nr
            dr, omega = (1-w)*self.pn_polar(t, True) + w*self.nr(t, 1) + dw*(nr-pn)
        radial = np.array([np.cos(phase), np.sin(phase), 0.])
        tangent = np.array([-radial[1], radial[0], 0.])
        return r*radial, dr*radial + r*omega*tangent

    def relative(self, t):
        return self.relative_state(t)[0]

    def bodies(self, t):
        if not np.isfinite(t) or t < EARLIEST:
            raise ValueError("Outside model domain")
        if t >= self.common+3:
            return []
        d, v = self.relative_state(t)
        return [(m, m*spin, f*d, f*v) for m, spin, f in
                zip(MASS, SPIN, (MASS[1], -MASS[0]))]
