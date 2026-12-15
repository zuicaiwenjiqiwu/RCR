import numpy as np
from .psf import apply_psf

def present(hdr, *, exposure=0., psf=True, glare=True, scientific=False):
    """Create an sRGB uint8 preview. Keep input HDR separately for photometry.

    Scientific preview bypasses the optical model and shoulder; explicit
    exposure is fixed for the frame. It never modifies the linear source.
    """
    a = np.asarray(hdr, dtype=np.float32)
    if a.ndim != 3 or a.shape[-1] != 3 or not np.isfinite(a).all() or (a < 0).any():
        raise ValueError("invalid linear RGB frame")
    if psf and not scientific:
        a = apply_psf(a, glare=glare)
    a = a * np.float32(2.**exposure)
    if not scientific:
        a = a / (1. + a)
    a = np.clip(a, 0., 1.)
    return np.rint(255*np.where(a <= .0031308, 12.92*a,
                               1.055*np.power(a, 1/2.4) - .055)).astype(np.uint8)
