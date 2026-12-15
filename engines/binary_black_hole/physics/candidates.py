"""Experimental FP64 metrics in the same coordinates as metric.py.

Each Kerr perturbation is s (1,n) (1,n)^T with |n|=1. The two-column
determinant lemma gives det(SKS) = Q-1, Q=s1*s2*(1-n1.n2)^2.
The spatial block I + sum s n n^T is positive definite, so completing
the square leaves exactly one negative direction for any positive
lapse squared. ADM uses 1/(1+sum s), hybrid uses a geometric interpolation
with (1-Q)/det(gamma) only in the open transition interval. For parallel
n the shift norm squared is s^2/(1+s), s=sum s_A, recovering Kerr-Schild.
For small s the norm is O(s^2), hence g00=-1+s+O(s^2).
"""
from dataclasses import dataclass

import numpy as np

from .metric import FLAT, kerr_term
from .orbit import blend


def _overlap(terms):
    if len(terms) == 1:
        return np.zeros(terms[0].shape[:-2])
    a, b = terms
    s = a[..., 0, 0]*b[..., 0, 0]
    cross = np.sum(a[..., 0, 1:]*b[..., 0, 1:], axis=-1)
    return (s-cross)**2 / s


@dataclass(frozen=True)
class Candidate:
    orbit: object
    model: str = "sks"
    low: float = .3
    high: float = .8
    start: float = -8.
    end: float = 3.

    def __post_init__(self):
        if self.model not in ("sks", "adm", "hybrid"):
            raise ValueError("Unknown metric model")
        if not 0 <= self.low < self.high < 1:
            raise ValueError("Require 0 <= low < high < 1")
        if not np.isfinite(self.start) or not self.start < self.end <= 3:
            raise ValueError("Require finite start < end <= 3")

    def _terms(self, t, point):
        point = np.asarray(point, dtype=float)
        if point.shape[-1:] != (3,) or not np.isfinite(t):
            raise ValueError("Expected finite time and (..., 3) points")
        o = self.orbit
        af = o.mf*o.chi
        if t >= o.common+self.end:
            zero = np.zeros(3)
            return [kerr_term(point, o.mf, af, zero, zero)]
        bodies = o.bodies(t)
        if len(bodies) not in (1, 2):
            raise ValueError("Expected one or two sources before merger")
        w = blend((t-o.common-self.start)/(self.end-self.start))
        return [kerr_term(point, (1-w)*m + w*o.mf/len(bodies), (1-w)*a + w*af,
                          (1-w)*center, (1-w)*v) for m, a, center, v in bodies]

    def q(self, t, point):
        return _overlap(self._terms(t, point))

    def raw(self, t, point):
        """Allow signature failures for diagnostics. Kerr disks remain excluded."""
        terms = self._terms(t, point)
        g = sum(terms, FLAT)
        if self.model == "sks" or len(terms) == 1:
            return g

        # Batched mesh transposes can otherwise make reshape copy the output.
        g = np.ascontiguousarray(g)
        rows = g.reshape(-1, 4, 4)
        active = slice(None)
        if self.model == "hybrid":
            q = _overlap(terms).reshape(-1)
            active = q > self.low
            if not active.any():
                return g
            q = q[active]

        gamma = rows[active, 1:, 1:]
        beta = rows[active, 0, 1:]
        shift = np.linalg.solve(gamma, beta[..., None])[..., 0]
        alpha2 = 1/(2+rows[active, 0, 0])
        if self.model == "hybrid":
            mid = q < self.high
            w = blend((q[mid]-self.low)/(self.high-self.low))
            sks = (1-q[mid])/np.linalg.det(gamma[mid])
            alpha2[mid] = np.exp((1-w)*np.log(sks) + w*np.log(alpha2[mid]))
        rows[active, 0, 0] = np.sum(beta*shift, axis=-1) - alpha2
        return g

    def metric(self, t, point):
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                g = self.raw(t, point)
                if not np.isfinite(g).all() or not (np.linalg.det(g) < 0).all():
                    raise ValueError("Unresolved non-Lorentzian or nonfinite metric")
                return g
        except (FloatingPointError, np.linalg.LinAlgError) as exc:
            raise ValueError("Unresolved metric") from exc
