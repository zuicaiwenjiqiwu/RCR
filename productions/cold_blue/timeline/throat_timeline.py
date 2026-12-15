"""Beyond the Throat | fixed 24 fps edit, independent affine camera clock.

The second-generation Teo-type metric has unit lapse. In its equatorial plane
a zero-angular-momentum geodesic has p_phi=p_theta=0 and p_l=gamma*beta,
E=gamma. Hence dt/dtau=gamma, dl/dt=beta and dphi/dt=2J/R^3 exactly;
there is no radial force. Integrating phi uses d(l/R)/dl=1/R^3. We retime
this *single* geodesic by an increasing C2 map from film time to proper
time. Do not interpret dl/d(film second) as a physical velocity.

The boosted ZAMO axes are a chosen camera mount, not an assumption of
gyroscope transport. Aim rotates relative to them without moving the eye.
All angles are degrees except the spacetime coordinates theta and phi.
Lengths and physical times are given in throat units (b0, b0/c).
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from engines.wormhole.physics import tetrad

FPS, FRAMES = 24, 600
SPIN, BETA = .05, -.10
GAMMA = 1 / math.sqrt(1 - BETA**2)
KEY_FRAMES = (0, 72, 168, 240, 288, 336, 384, 432, 480, 552, 576, 599)
DISTANCES = (12, 8, 4, 2, .8, 0, -1.5, -4, -7, -10, -11, -12)
VFOV = (45, 48, 55, 65, 70, 75, 75, 65, 55, 50, 50, 50)
_l = CubicSpline(KEY_FRAMES, DISTANCES, bc_type="natural")
_fov = PchipInterpolator(KEY_FRAMES, VFOV)
_aim = CubicSpline((0, 72, 110, 168, 240, 288, 336, 384, 432, 480),
                   (-6, -4, 2.4, 5.3, 1.35, .28, 0, -.6, -.8, 0), bc_type="clamped")
_pitch = CubicSpline((0, 72, 168, 240, 288, 336, 384, 432, 480),
                     (1.5, 1.75, -.9, -.42, -.12, 0, 1.2, 4., 5.), bc_type="clamped")


def _smooth(x):
    x = min(1., max(0., x))
    return x*x*x*(10 + x*(-15 + 6*x))


def state_at(frame):
    """Sample a real-valued frame index. Endpoint shutter taps are clamped."""
    if not math.isfinite(frame):
        raise ValueError("nonfinite frame index")
    f = min(599., max(0., float(frame)))
    l = float(_l(f))
    t = (l - DISTANCES[0])/BETA
    phi = (2*SPIN/BETA)*(l/math.hypot(1, l) - 12/math.sqrt(145))
    turn = _smooth((f-480)/72)
    yaw = float(_aim(f)) if f < 480 else 180.*turn
    pitch = float(_pitch(f)) if f < 480 else 5.-6.*turn
    a, b = map(math.radians, (yaw, pitch))
    forward = (-math.cos(a)*math.cos(b), math.sin(a)*math.cos(b), math.sin(b))
    vfov = float(_fov(f))
    hfov = 2*math.degrees(math.atan(16/9 * math.tan(math.radians(vfov)/2)))
    return dict(frame=int(f) if f.is_integer() else f, seconds=f/FPS,
                l=l, t=t, tau=t/GAMMA, beta=BETA, spin=SPIN,
                theta=math.pi/2, phi=phi, yaw=yaw, pitch=pitch,
                vfov=vfov, hfov=hfov, forward=forward,
                fade=1-_smooth((f-576)/23), title=_smooth((f-576)/13))


def frame_states():
    return [state_at(n) for n in range(FRAMES)]


def validate(states=None):
    """Check the complete track and the interior extrema of its clock rate."""
    states = frame_states() if states is None else states
    if len(states) != FRAMES or [s['frame'] for s in states] != list(range(FRAMES)):
        raise ValueError("missing frame or wrong sequence")
    stationary = _l.derivative(2).roots(extrapolate=False)
    rate = _l(np.r_[stationary, KEY_FRAMES], 1) * FPS / (GAMMA*BETA)
    if rate.min() <= 0:
        raise ValueError("proper time reverses")
    err = 0.
    directions = []
    for s in states:
        l, j, beta = s["l"], s["spin"], s["beta"]
        r = math.hypot(l, 1)
        w = 2*j/r**3
        co = np.array([[1.,0,0,0], [0,1.,0,0], [0,0,r,0], [-w*r,0,0,r]])
        eta = np.diag([-1.,1.,1.,1.])
        g = co.T @ eta @ co
        e = tetrad(l, j, beta)
        u = e[0]
        err = max(err, np.max(np.abs(e @ g @ e.T - eta)),
                  np.max(np.abs(g @ u - [-GAMMA, GAMMA*BETA, 0., 0.])))
        directions.append(s["forward"])
    if not np.isfinite(err) or err > 1e-12:
        raise ValueError("non-orthonormal observer or geodesic invariant drift")
    l = np.array([s["l"] for s in states])
    if not (l[336] == 0 and np.all(np.diff(l) < 0)):
        raise ValueError("expected one throat crossing at frame 336")
    d = np.asarray(directions)
    delta = 2*np.arcsin(np.clip(np.linalg.norm(np.diff(d, axis=0), axis=1)/2, 0., 1.))
    return dict(frames=FRAMES, throat_frame=336, speed_c=abs(BETA),
                min_dtau_per_film_second=float(rate.min()),
                max_dtau_per_film_second=float(rate.max()),
                max_frame_or_covector_error=float(err),
                peak_local_gaze_step_deg=float(np.degrees(delta).max()),
                elapsed_proper_time=states[-1]["tau"], phi_change_rad=states[-1]['phi'])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    states = frame_states()
    qa = validate(states)
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(dict(qa=qa, keyframes=KEY_FRAMES, frames=states),
                                       allow_nan=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(qa, allow_nan=False, indent=2))
