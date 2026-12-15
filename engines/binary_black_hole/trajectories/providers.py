"""Planar aligned-spin providers; no extrapolation or silent PN substitution."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from ..physics.orbit import Orbit, MASS, SPIN, EARLIEST, END, MATCH

SAMPLE = Path(__file__).resolve().parents[1] / "examples/gw150914.npz"
CB_SOURCE = "3dbadbd5af50355a71378f2cb76053da61f453e66bb61696334ae394909b1f42"


@dataclass(frozen=True)
class State:
    position: np.ndarray
    velocity: np.ndarray
    spin_chi: np.ndarray
    phase: float
    omega: float

    @property
    def x(self):
        return abs(self.omega)**(2/3)


class TrajectoryProvider:
    """Relative polar spline, Newtonian COM split, compatible with Candidate.bodies.

    'et' is relative ET without PN blending, 'pn15' the calibrated 1.5PN
    solution alone. 'cb4' uses the raw integration only in its domain.
    """
    def __init__(self, backend, cb=None, sample=SAMPLE):
        o = Orbit(sample)
        self.backend = backend
        self.common, self.mf, self.chi = o.common, o.mf, o.chi
        self.shift = self.rotation = 0.
        if backend == "pn15":
            self.domain = EARLIEST, END
            self.polar = o.pn_polar
        elif backend == "et":
            self.domain = o.nr.x[0], o.common
            self.polar = o.nr
        elif backend == "cb4" and cb is not None:
            with np.load(cb, allow_pickle=False) as data:
                if data["source"].item() != CB_SOURCE:
                    raise ValueError("Unknown CBwaves archive")
                t, pos, chi = data["time"], data["pos"], data["chi"]
                self.raw_sha = data["raw_sha256"].item()
                self.dt_s = float(data["dt"])
            if (t.ndim != 1 or len(t) < 4 or pos.shape != (len(t), 2, 3)
                    or chi.shape != pos.shape or not np.isfinite(pos).all()
                    or not np.allclose(chi, SPIN[:, None]*[0, 0, 1], atol=1e-11, rtol=0)
                    or not np.allclose(pos[..., 2], 0., atol=1e-12)):
                raise ValueError("Expected planar GW150914-like CBwaves input")
            d = pos[:, 0] - pos[:, 1]
            r = np.linalg.norm(d, axis=1)
            phi = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
            self.polar = CubicSpline(t, np.c_[r, phi], extrapolate=False)
            target = o.nr(MATCH, 1)[1]
            freq = self.polar(t, 1)[:, 1]
            idx = np.flatnonzero((freq[:-1] < target) & (freq[1:] >= target))
            if not len(idx):
                raise ValueError("No inspiral frequency match")
            i = idx[0]
            tc = brentq(lambda s: self.polar(s, 1)[1]-target, t[i], t[i+1])
            self.shift = tc-MATCH
            self.rotation = o.nr(MATCH)[1] - self.polar(tc)[1]
            # Disallow late numerically present but untrustworthy plunge points.
            stop = np.flatnonzero(r < 6.)
            self.domain = t[0]-self.shift, t[stop[0]-1 if len(stop) else -1]-self.shift
            if not self.domain[0] <= MATCH <= self.domain[1]:
                raise ValueError("Frequency match beyond inspiral")
        else:
            raise ValueError("Expected et, pn15, or cb4 with a CBwaves file")

    def state(self, t):
        if not self.domain[0] <= t <= self.domain[1]:
            raise ValueError(f"{self.backend} outside {self.domain}")
        s = float(t) + self.shift
        if self.backend == "cb4":
            s = np.clip(s, self.polar.x[0], self.polar.x[-1])
        r, phi = self.polar(s)
        dr, omega = self.polar(s, 1)
        phi += self.rotation
        radial = np.array([np.cos(phi), np.sin(phi), 0.])
        tangent = np.array([-radial[1], radial[0], 0.])
        factors = np.array([MASS[1], -MASS[0]])[:, None]
        return State(factors*r*radial, factors*(dr*radial+r*omega*tangent),
                     SPIN[:, None]*[0, 0, 1], float(phi), float(omega))

    def bodies(self, t):
        a = self.state(t)
        return list(zip(MASS, MASS*a.spin_chi[:, 2], a.position, a.velocity))
