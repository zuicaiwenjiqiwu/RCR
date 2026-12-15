"""E17: stationary single-hole control, NOT a binary event horizon finder."""
from types import SimpleNamespace

import numpy as np
from scipy.integrate import solve_ivp

from engines.binary_black_hole.physics.candidates import Candidate
from .run import kerr, rhs, hamiltonian, H


def benchmark(mass, chi, n=16, duration=20., perturbation=.01, rtol=1e-9):
    """Evolve inward/exact/outward ellipsoids simultaneously in frozen Kerr.

    duration in units of hole mass, n latitude nodes, 2*n longitude nodes.
    Only return compact diagnostics; no caustic or crossover filtering.
    """
    if not (mass > 0 and abs(chi) < 1 and n >= 2 and duration > 0
            and 0 < perturbation < 1 and rtol > 0
            and np.all(np.isfinite([mass, chi, duration, perturbation, rtol]))):
        raise ValueError("invalid benchmark parameters")
    # Always take the exact post-merger single-Kerr branch of Candidate.
    hole = SimpleNamespace(mf=mass, chi=chi, common=-duration*mass-10.)
    metric = Candidate(hole, "adm").metric
    x, p, form = kerr(hole, n)
    offsets = np.array([-perturbation, 0., perturbation])
    seeds = np.concatenate([np.column_stack((x*(1+d), p)) for d in offsets])
    times = np.linspace(0., -duration*mass, 9)
    sol = solve_ivp(lambda t, y: rhs(metric, t, y.reshape(-1, 6)).ravel(),
                    (0., times[-1]), seeds.ravel(), method="DOP853", t_eval=times,
                    rtol=rtol, atol=rtol*.01)
    if not sol.success or not np.all(np.isfinite(sol.y)):
        raise RuntimeError(sol.message)
    path = sol.y.T.reshape(len(times), 3, len(x), 6)
    pos = path[..., :3]
    delta = np.sqrt(np.sum(pos**2*form[0].diagonal(), axis=-1))-1
    peaks = np.max(abs(delta), axis=-1)
    # In stationary Kerr-Schild coordinates the exact seed rotates rigidly.
    omega = chi/(2*mass*(1+np.sqrt(1-chi**2)))
    target = (x[:, 0]+1j*x[:, 1])*np.exp(1j*omega*times[:, None])
    error = abs(target-(pos[:, 1, :, 0]+1j*pos[:, 1, :, 1]))
    energy = hamiltonian(metric, 0., pos, path[..., 3:])[0]
    return dict(mass=mass, chi=chi, per_seed=len(x), rtol=rtol,
                method="DOP853", nfev=sol.nfev, spatial_step=H,
                t_over_mass=(times/mass).tolist(), offsets=offsets.tolist(),
                max_abs_ellipsoid_radius_error=peaks.tolist(),
                exact_peak=float(peaks[:, 1].max()),
                exact_xyz_peak_over_mass=float(np.hypot(
                    error, pos[:, 1, :, 2]-x[:, 2]).max()/mass),
                max_energy_drift=float(abs(energy-energy[0]).max()),
                final_contraction_ratios=(peaks[-1, [0, 2]]/perturbation).tolist())
