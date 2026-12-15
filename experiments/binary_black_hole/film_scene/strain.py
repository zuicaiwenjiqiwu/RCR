"""Independent Einstein Toolkit (2,2) FFI diagnostics, not ADM-SKS emission."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.io import wavfile

from engines.binary_black_hole.datasets.extract import SHA
from engines.binary_black_hole.waveform.ffi import integrate, frequency, taper
from .observer import time_at

DELAY_M = 108.  # Illustrative alignment only, not a measured travel time.
RATE = 48000
SAMPLE = Path(__file__).resolve().parents[3]/"engines/binary_black_hole/examples/gw150914.npz"
SAMPLE_SHA = "c598e92a519b372c1a6dfcf532b74bb36e0310a47ab366ffdd21603aaf8e377e"


@lru_cache(maxsize=1)
def _waveform():
    if sha256(SAMPLE.read_bytes()).hexdigest() != SAMPLE_SHA:
        raise ValueError("Expected the audited E22 ET sample")
    with np.load(SAMPLE, allow_pickle=False) as data:
        if data["source"].item() != SHA:
            raise ValueError("ET archive mismatch")
        t, real, imag = data["psi4"].T
    h = integrate(t, real + 1j*imag, .04, taper(t))
    omega = frequency(t, h)
    keep = (t > 320) & (t < 1060)
    if not (np.isfinite(omega[keep]) & (omega[keep] > 0)).all():
        raise ValueError("Invalid h22 phase rate")
    peak = np.argmax(np.abs(h[keep]))
    amp = np.abs(h[keep][peak])
    return (CubicSpline(t[keep], h[keep]/amp, extrapolate=False),
            PchipInterpolator(t[keep], omega[keep], extrapolate=False),
            float(t[keep][peak]))


def overlay(seconds, width, height):
    """Transparent diagnostics only. The curve is a fixed 160 M history of Re(h22)."""
    if width < 16 or height < 9:
        raise ValueError("Invalid overlay size")
    h, _, _ = _waveform()
    t = time_at(seconds) + DELAY_M
    out = Image.new("RGBA", (width, height))
    d = ImageDraw.Draw(out)
    x = int(width*.035)
    y = int(height*.895)
    n = max(4, int(width*.3))
    wave = h(np.linspace(t-160., t, n)).real
    if not np.isfinite(wave).all():
        raise ValueError("ET display window outside validated range")
    coords = [(x+j, y-float(v)*height*.048) for j, v in enumerate(wave)]
    d.line((x, y, x+n-1, y), fill=(153, 210, 229, 82))
    d.line(coords, fill=(164, 224, 255, 215), width=max(1, width//750))
    r = max(1, width//600)
    x1, y1 = coords[-1]
    d.ellipse((x1-r, y1-r, x1+r, y1+r), fill=(255, 208, 142, 246))
    if width >= 256:
        try:
            font = ImageFont.load_default(size=max(8, width//76))
        except TypeError:  # Pillow < 10.1
            font = ImageFont.load_default()
        d.text((x, y+height*.049), "ET NR   /   Re h22", font=font, fill=(179, 211, 235, 213))
    return np.asarray(out)


def soundtrack(path):
    """Write a 40 s *sonification*, not time-stretched raw strain or a detector signal."""
    h, omega, peak_t = _waveform()
    sec = np.arange(RATE*40)/RATE
    t = time_at(sec) + DELAY_M
    amplitude = abs(h(t))
    pitch = 700.*omega(t)
    if not np.isfinite(pitch).all() or pitch.min() < 20 or pitch.max()*4 > RATE/2:
        raise ValueError("Waveform cannot be mapped to the audio band")
    phase = (2*np.pi/RATE)*np.cumsum(pitch)
    fade = np.sin(np.pi/2*np.clip(np.minimum(sec/1.6, (40-sec)/2.3), 0, 1))**2
    envelope = amplitude**.72 * fade
    # Same phase drive for all overtones, no artificial merger impact or music bed.
    body = np.sin(phase) + .22*np.sin(2*phase) + .07*np.sin(3*phase)
    side = .08*np.cos(phase) + .03*np.sin(4*phase)
    stereo = np.column_stack((body+side, body-side))*envelope[:, None]
    samples = np.rint(stereo * (24300/abs(stereo).max())).astype("<i2")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(target, RATE, samples)
    return dict(
        source="Wardell, Hinder & Bentivegna (2016), ET GW150914_28, Zenodo 155394 v1",
        credit="https://doi.org/10.5281/zenodo.155394", license="https://creativecommons.org/licenses/by/4.0/",
        archive_sha256=SHA, sample_sha256=SAMPLE_SHA, data="mp_psi4.h5 l2_m2_r100.00, single radius",
        changes="E22 complex FFI cutoff 0.04/M, normalized Re h22 overlay (160 M history), audible resynthesis",
        alignment="t_extraction = t_camera + 108 M, illustrative only", peak_strain_extraction_M=peak_t,
        limits="Independent NR, not ADM-SKS emission, physical audio or a detector response",
        mapping="f_Hz = 700 (-d arg h22 / d(t/M)), 2-4x overtones, amplitude |normalized h22|^0.72 + fades",
        pitch_range_Hz=[float(pitch.min()), float(pitch.max())], sample_rate=RATE,
        channels=2, samples_per_channel=len(samples), peak_pcm=int(abs(samples).max()),
        audio_sha256=sha256(target.read_bytes()).hexdigest())
