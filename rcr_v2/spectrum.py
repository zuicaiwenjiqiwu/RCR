"""Vacuum transfer for tabulated spectral radiance (frequency in Hz).

An RGB triplet does not encode the spectrum. No RGB fallback is performed
here. Missing support outside a tabulation is zero, so callers must choose
a sufficiently wide emitter grid before integrating observer passbands.
"""
import numpy as np


def shift_vacuum(emitter_hz, emitter_radiance, observer_hz, g):
    """Evaluate I_nu,obs(ν)=g³ I_nu,emit(ν/g), using linear frequency interpolation.

    The emitter table is one nonnegative spectrum; g can be a scalar or
    one per ray. Returns g.shape + observer_hz.shape. Energy conservation
    for an all-frequency integral follows the g⁴ law, not g³.
    """
    freq, light, target, ratio = map(lambda x: np.asarray(x, dtype=float),
                                     (emitter_hz, emitter_radiance, observer_hz, g))
    if (freq.ndim != 1 or light.shape != freq.shape or freq.size < 2 or
            np.any(np.diff(freq) <= 0) or np.any(freq <= 0) or np.any(target <= 0) or
            np.any(ratio <= 0) or np.any(light < 0) or
            not all(np.isfinite(x).all() for x in (freq, light, target, ratio))):
        raise ValueError("finite positive frequency/shift and increasing nonnegative spectrum required")
    law = ratio.reshape(ratio.shape + (1,) * target.ndim)
    return law**3 * np.interp(target / law, freq, light, left=0., right=0.)
