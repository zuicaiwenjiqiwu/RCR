"""Finite-radius single-mode fixed-frequency integration, angular frequencies."""
import numpy as np


def integrate(time, psi4, omega0, window=None):
    t, p = np.asarray(time, float), np.asarray(psi4, complex)
    if (t.ndim != 1 or len(t) < 8 or t.shape != p.shape or not np.isfinite(t).all()
            or not np.isfinite(p).all()):
        raise ValueError("Expected finite 1-D, equal length input")
    dt = (t[-1]-t[0])/(len(t)-1)
    if not dt > 0 or not np.allclose(np.diff(t), dt, rtol=1e-9, atol=0):
        raise ValueError("Need strictly increasing, uniform times")
    if not 0 < omega0 < np.pi/dt:
        raise ValueError("Expected 0 < omega0 < Nyquist")
    if window is not None:
        w = np.asarray(window, float)
        if w.shape != t.shape or not np.all((w >= 0) & (w <= 1)):
            raise ValueError("Invalid taper")
        p = p*w
    omega = 2*np.pi*np.fft.fftfreq(t.size, dt)
    h = np.fft.ifft(-np.fft.fft(p)/np.maximum(abs(omega), omega0)**2)
    return h


def taper(t, rise=120., discard=160., fall=150.):
    """Half-cosine ramps suppress the initial ET junk pulse and FFT wrap."""
    if rise <= 0 or fall <= 0 or discard+rise+fall >= t[-1]:
        raise ValueError("Invalid taper intervals")
    up = np.clip((t-discard)/rise, 0., 1.)
    down = np.clip((t[-1]-t)/fall, 0., 1.)
    return np.sin(np.pi/2*up)**2 * np.sin(np.pi/2*down)**2


def frequency(t, z, min_relative=.01):
    # d arg z / dt = Im(z'/z); use the unwrapped phase derivative to
    # avoid amplitude-derivative contamination. Mask unreliable neighbours.
    z = np.asarray(z)
    valid = np.abs(z) > min_relative*np.max(np.abs(z))
    good = valid[1:-1] & valid[:-2] & valid[2:]
    omega = -np.gradient(np.unwrap(np.angle(z)), t)
    omega[~np.r_[False, good, False]] = np.nan
    return omega
