"""Versioned merger-transition configurations; the frozen V1 is unchanged."""
from dataclasses import dataclass, field
from math import exp, isfinite

import numpy as np

from ..physics.candidates import Candidate
from ..physics.metric import kerr_term
from ..physics.orbit import blend

BASELINE_COMMIT = "26a2ca5c03c2a26f2fff70cb0ea15e4ae0c1acfc"
BASELINE_SAMPLE_SHA256 = "c598e92a519b372c1a6dfcf532b74bb36e0310a47ab366ffdd21603aaf8e377e"


@dataclass(frozen=True)
class Window:
    """Coordinate times relative to the first positive common-horizon sample."""
    start: float = -8.
    end: float = 3.
    shape: str = "quintic"

    def __post_init__(self):
        if not all(map(isfinite, (self.start, self.end))) or not self.start < self.end <= 3.:
            raise ValueError("Require finite start < end <= 3M")
        if self.shape not in ("quintic", "septic", "bump"):
            raise ValueError("Unknown transition shape")

    def evaluate(self, t_relative):
        """Return W, dW/dt, d²W/dt²; derivatives vanish on the plateaus."""
        if not isfinite(t_relative):
            raise ValueError("Expected finite time")
        width = self.end - self.start
        u = (t_relative - self.start) / width
        if u <= 0.:
            return 0., 0., 0.
        if u >= 1.:
            return 1., 0., 0.
        v = 1. - u
        if self.shape == "quintic":
            w = float(blend(u))
            d = 30. * (u*v)**2
            dd = 60. * u*v*(1.-2.*u)
        elif self.shape == "septic":
            a = min(u, v)
            w = a**4 * (35. + a*(-84. + a*(70. - 20.*a)))
            if u > .5:
                w = 1. - w
            d = 140. * (u*v)**3
            dd = 420. * (u*v)**2*(1.-2.*u)
        else:
            # Logistic of log(exp(-1/u)/exp(-1/v)). Beyond this
            # bound both derivative tails are below FP64 significance.
            if min(u, v) < 1./720.:
                return float(u > .5), 0., 0.
            z = 1./v - 1./u
            p = exp(-abs(z))
            w = 1./(1.+p) if z >= 0 else p/(1.+p)
            wv = p/(1.+p)**2
            dz = v**-2 + u**-2
            ddz = 2.*(v**-3 - u**-3)
            d = wv*dz
            dd = wv*((1.-2.*w)*dz*dz + ddz)
        return w, d/width, dd/(width*width)


@dataclass(frozen=True)
class Transition:
    mass: Window = field(default_factory=Window)
    spin: Window = field(default_factory=Window)
    center: Window = field(default_factory=Window)
    boost: Window = field(default_factory=Window)
    boost_rule: str = "independent"

    def __post_init__(self):
        if self.boost_rule not in ("independent", "center_derivative"):
            raise ValueError("Unknown boost rule")
        if self.boost_rule == "center_derivative" and self.boost != self.center:
            raise ValueError("Kinematic boost requires the center window")
        if (self.boost_rule == "center_derivative"
                and self.center.shape == "quintic"):
            raise ValueError("Use septic or bump for a C² center-derivative boost")

    @property
    def end(self):
        return max(w.end for w in (self.mass, self.spin, self.center, self.boost))


@dataclass(frozen=True)
class TransitionCandidate(Candidate):
    """Opt-in configuration for E19, using the unchanged ADM reconstruction."""
    transition: Transition = field(default_factory=Transition)

    def __post_init__(self):
        super().__post_init__()
        if (self.start, self.end) != (-8., 3.):
            raise ValueError("Configure window offsets with transition, not legacy start/end")

    def _terms(self, t, point):
        point = np.asarray(point, dtype=float)
        if point.shape[-1:] != (3,) or not np.isfinite(t):
            raise ValueError("Expected finite time and (..., 3) points")
        o, tr = self.orbit, self.transition
        u = t-o.common
        af = o.mf*o.chi
        if u >= tr.end:
            zero = np.zeros(3)
            return [kerr_term(point, o.mf, af, zero, zero)]
        bodies = o.bodies(t)
        if len(bodies) not in (1, 2):
            raise ValueError("Expected one or two sources before merger")
        wm = tr.mass.evaluate(u)[0]
        wa = tr.spin.evaluate(u)[0]
        wc, dwc, _ = tr.center.evaluate(u)
        wv = tr.boost.evaluate(u)[0]
        terms = []
        for m, a, center, velocity in bodies:
            v = ((1.-wc)*velocity - dwc*center if tr.boost_rule == "center_derivative"
                 else (1.-wv)*velocity)
            terms.append(kerr_term(point, (1.-wm)*m + wm*o.mf/len(bodies),
                                   (1.-wa)*a + wa*af, (1.-wc)*center, v))
        return terms


def frozen_v1(orbit):
    """Unmodified baseline, deliberately not routed through an experiment."""
    return Candidate(orbit, model="adm", start=-8., end=3.)
