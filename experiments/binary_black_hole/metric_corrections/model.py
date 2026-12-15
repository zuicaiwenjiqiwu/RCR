"""E31 research-only compact perturbations of the frozen ADM-SKS V1."""
from dataclasses import dataclass

import numpy as np

from engines.binary_black_hole.physics.candidates import Candidate
from engines.binary_black_hole.physics.orbit import blend


@dataclass(frozen=True)
class Correction:
    """Dimensionless log-lapse, contravariant shift and log-spatial scale."""

    lapse: float = 0.
    shift: float = 0.
    spatial: float = 0.

    def __post_init__(self):
        v = np.asarray([self.lapse, self.shift, self.spatial], dtype=float)
        if v.shape != (3,) or not np.isfinite(v).all() or abs(v).max() > .5:
            raise ValueError("Require finite scalar amplitudes in [-0.5, 0.5]")


@dataclass(frozen=True)
class CorrectedADM(Candidate):
    """Same time and (...,3) point API; never selected by a default engine."""

    model: str = "adm"
    correction: Correction = Correction()

    def __post_init__(self):
        super().__post_init__()
        if self.model != "adm" or (self.start, self.end) != (-8., 3.):
            raise ValueError("E31 requires the frozen ADM V1 baseline")
        if not isinstance(self.correction, Correction):
            raise TypeError("Expected a Correction")

    def envelope(self, t, point):
        x = np.asarray(point, dtype=float)
        u = (t-self.orbit.common-self.start)/(self.end-self.start)
        if not 0 < u < 1:
            return np.zeros(x.shape[:-1])
        terms = self._terms(t, x)
        if len(terms) == 1:
            return np.zeros(x.shape[:-1])
        # A duplicated source at one center must not perturb the analytic
        # isolated limit. Use unblended centers, not the tapered separation
        # (the latter already receives the compact time weight).
        bodies = self.orbit.bodies(t)
        delta = np.asarray(bodies[0][2])-np.asarray(bodies[1][2])
        separation = blend((delta@delta)/.5**2)
        # Bound by 1 via AM-GM. Form fractions before multiplying.
        a, b = (term[..., 0, 0] for term in terms)
        den = 1 + a + b
        overlap = 4*(a/den)*(b/den)
        # Unit radial plateau through 3M; zero from 6M. The time bump
        # and its first two derivatives vanish at the blend endpoints.
        radial = blend((36.-np.sum(x*x, axis=-1))/27.)
        return (4*u*(1-u))**3 * radial * overlap * separation

    def raw(self, t, point):
        metric = super().raw(t, point)
        c = self.correction
        if c == Correction():
            return metric
        w = self.envelope(t, point)
        if not np.any(w):
            return metric
        # Reconstruct the ADM pieces, then apply closed-form S=c*w*I.
        # Here g_0i is covariant, whereas the shift ansatz is contravariant.
        rows = metric.reshape(-1, 4, 4)
        active = w.reshape(-1) != 0.
        s = w.reshape(-1)[active]
        beta_cov = rows[active, 0, 1:]
        gamma = rows[active, 1:, 1:]
        beta = np.linalg.solve(gamma, beta_cov[..., None])[..., 0]
        norm2 = np.sum(beta*beta_cov, axis=-1)
        lapse2 = norm2 - rows[active, 0, 0]
        if np.any(lapse2 <= 0.):
            raise ValueError("Unresolved V1 lapse")
        factor = np.exp(c.spatial*s)
        shift_factor = 1. + c.shift*s
        rows[active, 1:, 1:] = gamma*factor[:, None, None]
        cov = beta_cov*(factor*shift_factor)[:, None]
        rows[active, 0, 1:] = rows[active, 1:, 0] = cov
        rows[active, 0, 0] = norm2*factor*shift_factor**2-lapse2*np.exp(2*c.lapse*s)
        return metric
