"""Separate the screen clock from a single integrated free-fall trajectory."""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "productions/beyond_the_horizon/configs/production_config.json"


def read_config(path=CONFIG):
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    if cfg["schema"] != "rcr.horizon.v1" or cfg["accretion_disk"] is not False:
        raise ValueError("Expected rcr.horizon.v1 with disk disabled")
    d, h = cfg["duration_s"], cfg["crossing_s"]
    camera = cfg["camera"]
    if "tracks" in camera:
        if "keyframes" in camera or set(camera["tracks"]) != {"yaw", "pitch"}:
            raise ValueError("Specify legacy keyframes or exactly two independent gaze tracks")
        tracks = list(camera["tracks"].values())
    else:
        tracks = [camera["keyframes"]]
    if not (d == 45 and 23 <= h <= 29 and 0 < cfg["camera"]["hfov_deg"] < 179
            and all(len(keys) >= 2
                    and all(len(k) == 3 and all(math.isfinite(x) for x in k) for k in keys)
                    and keys[0][0] == 0 and keys[-1][0] == d
                    and all(a[0] < b[0] for a, b in zip(keys, keys[1:]))
                    and ("tracks" not in camera or all(abs(k[2]) < 1 for k in keys))
                    for keys in tracks)):
        raise ValueError("Invalid film duration, crossing or camera keys")
    for settings in cfg["profiles"].values():
        if (not all(isinstance(i, int) and i > 0 for i in settings.values())
                or any(settings[k] % 2 for k in ("width", "height", "pano_width"))
                or settings["width"] * 9 != settings["height"] * 16):
            raise ValueError("Profiles must use positive integer parameters and even 16:9 frames")
    return cfg


def proper_time(t, crossing, duration, tau_h, tau_end):
    """Two monotone cubic Hermite segments, with a shared harmonic-mean slope.

    Units are geometric mass M, NOT screen seconds. The event is provided by
    the solver. No extrapolation through the inner model boundary is allowed.
    """
    if not (0 <= t <= duration and 0 < crossing < duration and 0 < tau_h < tau_end):
        raise ValueError("Time map requires a plunge crossing followed by an interior segment")
    left, right = tau_h / crossing, (tau_end - tau_h) / (duration - crossing)
    mid = 2 * left * right / (left + right)
    if t <= crossing:
        x, y, span, a, b, u = 0, tau_h, crossing, left, mid, t / crossing
    else:
        span = duration - crossing
        x, y, a, b, u = tau_h, tau_end, mid, right, (t - crossing) / span
    return x + (y - x) * u * u * (3 - 2 * u) + span * u * (1 - u) * ((1 - u) * a - u * b)


def gaze(keys, t, *, biased=False):
    """Yaw right positive, pitch up positive. Quintic ease with C² joins."""
    for left, right in zip(keys, keys[1:]):
        if left[0] <= t <= right[0]:
            x = (t - left[0]) / (right[0] - left[0])
            if biased:
                # For |bias| < 1 the time warp is monotone. The quintic still
                # stops with zero velocity AND acceleration at every extremum.
                x += left[2] * x * (1 - x)
            k = x ** 3 * (10 + x * (-15 + 6 * x))
            if biased:
                return left[1] + k * (right[1] - left[1])
            return [a + k * (b - a) for a, b in zip(left[1:], right[1:])]
    raise ValueError("Time outside camera trajectory")


def camera_angles(camera, t):
    """Legacy paired keys or independent [seconds, degrees, outgoing bias] tracks."""
    if "tracks" not in camera:
        return gaze(camera["keyframes"], t)
    return [gaze(camera["tracks"][axis], t, biased=True) for axis in ("yaw", "pitch")]


def proof_indices(cfg, fps):
    horizon = round(cfg["crossing_s"] * fps)
    return sorted({round(s * fps) for s in (0, 6, 14, 17, 19, 22, 25, 30, 35, 39, 42, 44.5)}
                  | {horizon - 1, horizon, horizon + 1})


def frame_state(worldline, cfg, fps, frame):
    t = frame / fps
    h, d = cfg["crossing_s"], cfg["duration_s"]
    tau = proper_time(t, h, d, worldline.tau_horizon, worldline.tau_end)
    state = dict(worldline.sample(tau))
    yaw, pitch = camera_angles(cfg["camera"], t)
    inside = tau >= worldline.tau_horizon
    # Status is inferred from the scenario's event, never a local sensor.
    if (state["radius"] - (1 + math.sqrt(1 - cfg["worldline"]["spin"] ** 2))) * (
            1 if inside else -1) > 1e-6:
        raise ValueError("Worldline and horizon event disagree")
    state.update(frame=frame, time_s=t, duration_s=d, crossing_s=h,
                 yaw_deg=yaw, pitch_deg=pitch, hfov_deg=cfg["camera"]["hfov_deg"],
                 proper_time_M=tau, horizon_status="inside" if inside else "outside",
                 frequency_shift=None)
    return state


def anchors(frame, count, stride):
    """Draft anchor bracket; last frame is always solved, never extrapolated."""
    if not (0 <= frame < count and stride > 0):
        raise ValueError("Invalid frame/stride")
    first = frame // stride * stride
    last = min(first + stride, count - 1)
    if frame == first or frame == last:
        return frame, frame, 0.
    return first, last, (frame - first) / (last - first)
