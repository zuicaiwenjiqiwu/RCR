"""E40–E42: paired finite-budget and quadrature tests at E47 camera centers."""
import argparse
import json
from pathlib import Path

import numpy as np

from ..film_scene import camera, frame_at
from .run import Candidate, Orbit, SAMPLE, audit, render, srgb


def difference(a, b, extent):
    """Pixel-center solid angle weights; no common-pixel survivor selection."""
    x, s = a
    y, t = b
    h, w = s.shape
    v, u = np.indices(s.shape) + .5
    da = 2*extent/w
    omega = da**2 / (1+da**2*((u-w/2)**2+(v-h/2)**2))**1.5
    d = abs(srgb(x[..., :3]).astype(float)-srgb(y[..., :3])).max(-1)
    flux = [(r[..., 0]*omega).sum() for r in (x, y)]
    return dict(flux=flux, relative_flux_delta=float(flux[0]/flux[1]-1),
                max_linear=float(abs(x[..., 0]-y[..., 0]).max()),
                display_p99=float(np.percentile(d, 99)), display_max=int(d.max()),
                pixels_over_8=int((d > 8).sum()), status_changes=int((s != t).sum()))


def measure(device, match):
    orbit = Orbit(SAMPLE)
    rows, devices = [], {}
    for time in (450., 800., 875., 895., 898., 910.):
        for label, start in (("wide", -12.), ("v1", -8.)):
            model = Candidate(orbit, "adm", start=start)
            pos, _, extent = frame_at(model, time)
            row = dict(time_M=time, model=label, position=pos.tolist(), extent=extent)
            print(label, time, flush=True)
            def sample(width, budget, h, quality, split=None):
                state = camera(model, time, width)
                a, s, meta = render(model, time, state, budget, h, device, match, "analytic",
                                    quality=quality, split_M=split)
                if not np.isin(s, [0, 1]).all():
                    raise RuntimeError("numerical failure")
                devices[quality] = {k:v for k,v in meta.items() if not k.endswith("_s")}
                return a, s

            # Same emission and geodesic; only transfer quadrature changes.
            if label == "wide" and time in (450., 898.):
                one = sample(96, 80., .125, "film_midpoint")
                film = sample(96, 80., .125, "film")
                dense = sample(96, 80., .0625, "film_dense")
                row["quadrature_96x54"] = dict(midpoint_vs_dense=difference(one, dense, extent),
                    film_vs_dense=difference(film, dense, extent),
                    same_step=difference(one, film, extent))
            if label == "wide":
                row["mean_R_32x18_80M"] = {
                    q:float(sample(32, 80., .125, q)[0][..., 0].mean())
                    for q in ("legacy", "film", "film_smooth", "film_unshifted")}
            for budget in (160., 240., 320.):
                a, s = sample(32, budget, .125, "film", budget-80.)
                report = audit(a, s, budget, split_M=budget-80.)
                active = np.isfinite(a[..., 11])
                delta = abs(a[..., 0]-a[..., 10]-a[..., 9])[active]
                if not np.allclose(delta, 0., rtol=0., atol=1.e-11):
                    raise RuntimeError("suffix partition failure")
                report["sphere_after_split"] = int((active & (s == 1)).sum())
                report["active_after_split"] = int(active.sum())
                report["suffix_above_1e_6"] = int((a[..., 9] > 1.e-6).sum())
                row[f"to_{int(budget)}M"] = report
            rows.append(row)
    return dict(devices=devices, step_M=.125, sphere_M=16, camera="E47, center samples, 32x18",
                limits="measured disk suffix only, no bound outside budget or on missing sky",
                samples=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=["cpu", "gpu"], required=True)
    parser.add_argument("--match", default="")
    args = parser.parse_args()
    result = measure(args.device, args.match)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
