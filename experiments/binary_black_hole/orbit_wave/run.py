"""E20 & E22: run from repo root with python -m experiments.binary_black_hole.orbit_wave.run."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.interpolate import CubicSpline
from scipy.signal.windows import tukey
from matplotlib.figure import Figure

from engines.binary_black_hole.trajectories.providers import TrajectoryProvider, SAMPLE, CB_SOURCE
from engines.binary_black_hole.datasets.extract import SHA
from engines.binary_black_hole.waveform.ffi import integrate, frequency, taper


def save(path, report):
    path.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")


def compare(out, cb, fine):
    providers = {"et": TrajectoryProvider("et"), "pn15": TrajectoryProvider("pn15"),
                 "cb4": TrajectoryProvider("cb4", cb), "cb4_fine": TrajectoryProvider("cb4", fine)}
    if not np.isclose(providers["cb4_fine"].dt_s*2, providers["cb4"].dt_s, atol=0):
        raise ValueError("Require a half-step repeat")
    t = np.arange(100., 551.)
    fields = {}
    report = dict(cb_source=CB_SOURCE, ET_source=SHA, align_t_M=450,
                  alignment="ET relative phase + first ascending CB orbital frequency match",
                  caution="Not equivalent gauges or independent error estimates; no merger.",
                  columns=["phase_rad", "M_Omega", "x", "separation_M"])
    for name, provider in providers.items():
        states = [provider.state(s) for s in t]
        fields[name] = np.array([[a.phase, a.omega, a.x, np.linalg.norm(a.position[0]-a.position[1])]
                                 for a in states])
        item = dict(domain_M=provider.domain, cb_time_offset_M=provider.shift, rotation_rad=provider.rotation)
        if name.startswith("cb4"):
            item.update(dt_s=provider.dt_s, raw_sha256=provider.raw_sha)
        report[name] = item
    diff = fields["cb4"]-fields["cb4_fine"]
    report["cb_halfstep_max_abs"] = abs(diff).max(axis=0).tolist()
    fig = Figure(figsize=(8, 7), layout="constrained")
    axes = fig.subplots(3, 1, sharex=True)
    for key, label in [("pn15", "1.5PN"), ("cb4", "CBwaves (4PN on)")]:
        delta = fields[key]-fields["et"]
        report[key]["rms_vs_ET_100_550"] = np.sqrt(np.mean(delta**2, axis=0)).tolist()
        for j, ax in enumerate(axes):
            ax.plot(t, delta[:, j], label=label)
            ax.set_ylabel(["Phase diff. [rad]", "M ΔΩ", "Δx"][j])
            ax.axvline(450, lw=.7, color="0.6")
            ax.grid(alpha=.2)
    axes[0].legend()
    axes[0].set_title("Orbit diagnostics relative to ET punctures • matched at 450 M")
    axes[-1].set_xlabel("t/M")
    fig.savefig(out/"orbits.png", dpi=150)
    np.savez_compressed(out/"orbits.npz", t=t, **fields)
    save(out/"orbit_validation.json", report)


def relative(a, b):
    return float(np.linalg.norm(a-b)/np.linalg.norm(b))


def waveform(out):
    with np.load(SAMPLE, allow_pickle=False) as source:
        if source["source"].item() != SHA:
            raise ValueError("Unknown ET archive")
        t, re, im = source["psi4"].T
    p = re+1j*im
    w = taper(t)
    h = integrate(t, p, .04, w)
    dt = np.mean(np.diff(t))
    keep = (t >= 320) & (t <= 1060)
    d2 = (-h[4:]+16*h[3:-1]-30*h[2:-2]+16*h[1:-3]-h[:-4])/(12*dt**2)
    sensitivity = []
    for rise in [80., 120., 160.]:
        for cutoff in [.03, .04, .05]:
            q = integrate(t, p, cutoff, taper(t, rise=rise))
            sensitivity.append(dict(rise_M=rise, omega0=cutoff, relative_L2_vs_nominal=relative(q[keep], h[keep]),
                                    peak_amplitude=float(max(abs(q[keep])))))
    psi_freq, h_freq = frequency(t, p), frequency(t, h)
    np.savez_compressed(out/"psi4.npz", time=t, psi4_22=p, window=w, source=SHA)
    np.savez_compressed(out/"strain.npz", time=t, h22=h, plus=h.real, cross=-h.imag, analysis=keep)
    np.savez_compressed(out/"frequency.npz", time=t, psi4_omega=psi_freq, strain_omega=h_freq)
    # Frequency comparison only for early inspiral. Vary an approximate propagation delay.
    et = TrajectoryProvider("et")
    delays = {}
    for delay in [100, 108, 116]:
        sel = (t-delay >= 300) & (t-delay <= 700) & np.isfinite(h_freq)
        orb2 = np.array([2*et.state(s-delay).omega for s in t[sel]])
        delays[str(delay)] = float(np.sqrt(np.mean((h_freq[sel]-orb2)**2)))
    # Audio is an illustrative 65 solar-mass scaling, NOT a detector response.
    rate = 48000
    M_s = 65*4.925490947e-6
    times = np.arange(0, (1060-320)*M_s, 1/rate)/M_s+320
    audio = CubicSpline(t, h.real)(times)*tukey(len(times), .05)
    wavfile.write(out/"chirp.wav", rate, np.int16(audio/np.max(abs(audio))*30000))
    fig = Figure(figsize=(10, 7), layout="constrained")
    axes = fig.subplots(3, 1, sharex=True)
    for ax, a, ylabel in zip(axes[:2], (p, h), ["Ψ₄ (2,2)", "h (2,2)"]):
        ax.plot(t[keep], a.real[keep], lw=.9, label="Real")
        ax.plot(t[keep], a.imag[keep], lw=.8, label="Imaginary")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=.2)
    axes[0].legend()
    axes[0].set_title("ET GW150914_28 • finite extraction radius 100 M • single mode")
    axes[2].plot(t[keep], h_freq[keep], label="−d arg h / dt")
    axes[2].set_ylabel("M ω")
    axes[2].set_xlabel("Extraction time t/M")
    axes[2].legend()
    fig.savefig(out/"waveform.png", dpi=150)
    save(out/"waveform_validation.json", dict(
        source="Wardell, Hinder & Bentivegna (2016), Zenodo 155394 v1, CC BY 4.0; ET GW150914_28",
        source_sha256=SHA, sample_sha256=hashlib.sha256(SAMPLE.read_bytes()).hexdigest(),
        mode="l2_m2_r100.00 only; raw table normalization, no r scaling or extrapolation",
        convention="Psi4 = d2(hplus - i hcross)/dt2 assumed; not a detector strain",
        samples=len(t), dt_M=dt, omega0=.04, analysis_M=[320, 1060], rise_M=[160, 280],
        fall_duration_M=150, peak_h_t_M=t[keep][abs(h[keep]).argmax()],
        peak_psi4_t_M=t[keep][abs(p[keep]).argmax()],
        ddh_vs_psi4_relative_L2=relative(d2[keep[2:-2]], p[keep]),
        half_cadence_relative_L2=relative(integrate(t[::2], p[::2], .04, w[::2])[keep[::2]], h[::2][keep[::2]]),
        cutoff_taper=sensitivity, omega_vs_twice_ET_rms_by_assumed_delay_M=delays,
        audio="real(h22), 65 Msun, 48 kHz, amplitude normalized and Tukey taper 0.05",
        limits="Independent NR data, not ADM-SKS emission. One radius/mode; no radius-convergence test."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cb", type=Path, nargs=2, metavar=("COARSE", "FINE"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    waveform(args.out)
    if args.cb:
        compare(args.out, *args.cb)
