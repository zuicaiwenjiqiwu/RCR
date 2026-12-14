"""Single, linear-light focal-plane PSF and explicit display transform.

No transfer function or highlight threshold in apply_psf. At the boundary we
assume a black exterior: sources can lose light off-sensor. A point renderer
should deposit flux before calling this, not pre-apply a second camera PSF.
"""
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import convolve2d


def psf_kernel(sigma=.54, *, kind="gaussian", beta=2.7, radius=None):
    """Unit discrete 2-D response. Moffat sigma denotes its scale, not RMS."""
    if sigma <= 0 or beta <= 1 or kind not in ("gaussian", "moffat", "mixed"):
        raise ValueError("invalid PSF")
    if radius is None:
        radius = int(np.ceil((5 if kind == "gaussian" else 15) * sigma))
    if radius < 0:
        raise ValueError("negative radius")
    x = np.arange(-radius, radius + 1, dtype=float)
    r2 = (x[:, None]**2 + x**2) / sigma**2
    g = np.exp(-.5 * r2)
    m = (1 + r2)**-beta
    if kind == "mixed":
        return .975*g/g.sum() + .025*m/m.sum()
    p = g if kind == "gaussian" else m
    return p/p.sum()


def apply_psf(hdr, *, glare=True, sigma=.53, kind="gaussian"):
    """Conservatively redistribute energy. No lens geometry enters the PSF."""
    a = np.asarray(hdr, dtype=np.float32)
    if a.ndim != 3 or a.shape[-1] != 3 or sigma <= 0:
        raise ValueError("expected H×W×3 HDR and positive sigma")
    if not np.isfinite(a).all() or (a < 0).any():
        raise ValueError("invalid radiance")
    def blur(s):
        return gaussian_filter(a, (s, s, 0), mode="constant", truncate=5.)
    if kind == "gaussian":
        core = blur(sigma)
    else:
        k = psf_kernel(sigma, kind=kind)
        core = np.stack([convolve2d(c, k, mode="same") for c in a.transpose(2,0,1)], -1)
    if not glare:
        return core
    # Wings are a convex mixture, not additive duplication of the bright pass.
    return .959*core + .032*blur(2.5) + .009*blur(9.0)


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
