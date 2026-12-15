"""E45/48: sparse screen-space refinement of rays, never of finished images."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from experiments.binary_black_hole.disk_transfer import run as disk

# Four auxiliary strata + center, equal weights, exact second moment for
# a linear screen coordinate on the unit square: 4a^2/5 = 1/12.
A = (5 / 48)**.5
OFFSETS = ((-A, -A), (A, -A), (-A, A), (A, A))


def critical(rgb, status, xyz, threshold=26, chord=1.25):
    """Mark both sides of high-contrast, causal and strongly lensed edges."""
    code = disk.srgb(rgb).astype(np.int16)
    mask = np.zeros_like(status, dtype=bool)
    for axis in (0, 1):
        left = [slice(None)] * 2
        right = left.copy()
        left[axis] = slice(None, -1)
        right[axis] = slice(1, None)
        l, r = tuple(left), tuple(right)
        change = status[l] != status[r]
        resolved = (status[l] == 1) & (status[r] == 1)
        edge = np.max(np.abs(code[l] - code[r]), axis=-1) >= threshold
        bent = resolved & (np.sum((xyz[l] - xyz[r])**2, axis=-1) >= chord**2)
        mask[l] |= change | edge | bent
        mask[r] |= change | edge | bent
    return mask


def render_frame(model, t, width, device='gpu', match='', budget=80., step=.125, aa=True):
    from experiments.binary_black_hole.film_scene import camera, background
    start = perf_counter()
    calls = []

    def sample(**kwargs):
        state = camera(model, t, width, **kwargs)
        values, status, info = disk.render(model, t, state, budget, step,
                                           device, match, "analytic", quality="film")
        if not np.isin(status, (0, 1)).all():
            raise RuntimeError(f"Non-physical or failed rays at {t}M")
        rgb = values[..., :3] + background(values, status)
        if not np.isfinite(rgb).all() or np.any(rgb < 0):
            raise RuntimeError("Invalid linear RGB")
        calls.append(dict(opencl=info, rays=status.size,
                          unresolved=int((status == 0).sum())))
        return rgb, status, values[..., 13:16]

    rgb, status, xyz = sample()
    mask = critical(rgb, status, xyz) if aa else np.zeros_like(status, dtype=bool)
    del xyz
    row, col = np.nonzero(mask)
    frac = (status == 0).astype(float)
    delta = np.zeros(1, dtype=float)
    if row.size:
        before = disk.srgb(rgb[mask]).astype(np.int16)
        for dx, dy in OFFSETS:
            sub, tags, _ = sample(row=row, col=col, dx=dx, dy=dy)
            rgb[mask] += sub
            frac[mask] += tags == 0
        rgb[mask] /= 5
        frac[mask] /= 5
        delta = np.abs(before - disk.srgb(rgb[mask])).max(axis=-1)
    report = dict(time_M=float(t), width=width, height=status.shape[0],
                  step_M=step, budget_M=budget, aa=aa, quality="film",
                  refined_pixels=row.size, total_rays=sum(c["rays"] for c in calls),
                  unresolved_centers=int((status == 0).sum()),
                  mixed_pixels=int(np.count_nonzero((frac > 0) & (frac < 1))),
                  center_to_aa_max_channel_code_change_selected_p99=float(np.percentile(delta, 99)),
                  all_pixel_mean_linear_rgb=rgb.mean(axis=(0, 1)).tolist(),
                  wall_s=perf_counter()-start,
                  kernel_s=sum(c["opencl"]["kernel_s"] for c in calls), calls=calls)
    return rgb, status, frac, report


def require_mig(dev):
    name = dev.name.upper()
    if not ("A100" in name and "MIG" in name and "1G.5GB" in name
            and 4*(1<<30) <= dev.global_mem_size <= 6*(1<<30)
            and "NVIDIA" in dev.vendor.upper()):
        raise RuntimeError("Expected an NVIDIA A100 MIG 1g.5gb instance")
    return dict(device=dev.name, driver=dev.driver_version, bytes=dev.global_mem_size)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--times", type=int, nargs="+", default=disk.TIMES)
    p.add_argument("--match", default="")
    p.add_argument("--device", choices=["cpu", "gpu"], default="gpu")
    p.add_argument("--step", type=float, default=.125)
    p.add_argument("--budget", type=float, default=80.)
    p.add_argument("--no-aa", action="store_true")
    p.add_argument("--mig", action="store_true", help="E46: strict device check + warm repeats")
    p.add_argument("--model", choices=["wide", "v1"], default="wide")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()) or len(set(args.times)) != len(args.times):
        p.error("Use empty output and unique times")
    if args.mig and args.device != "gpu":
        p.error("MIG requires a GPU")
    model = disk.Candidate(disk.Orbit(disk.SAMPLE), "adm", start=-12. if args.model == "wide" else -8.)
    hardware = None
    if args.mig:
        hardware = require_mig(disk.compile_kernel("gpu", args.match, "analytic")[1])
    records = []
    for t in args.times:
        for trial in range(3 if args.mig else 1):
            rgb, tags, frac, report = render_frame(model, t, args.width, args.device, args.match,
                                                  args.budget, args.step, not args.no_aa)
            pixels = disk.srgb(rgb)
            digest = hashlib.sha256(pixels.tobytes()+tags.tobytes()+frac.tobytes()).hexdigest()
            report.update(model=args.model, mig=hardware, trial=trial, pixel_and_mask_sha256=digest)
            if trial and records[-1]["pixel_and_mask_sha256"] != digest:
                raise RuntimeError("Non-deterministic repeat")
            if not trial:
                Image.fromarray(pixels).save(args.output / f"{t}.png")
                Image.fromarray(tags).save(args.output / f"{t}_center_status.png")
                Image.fromarray(np.rint(frac*255).astype('uint8')).save(args.output / f"{t}_uncertainty.png")
            records.append(report)
            (args.output / "results.json").write_text(json.dumps(records, indent=2, allow_nan=False)
                                                        + "\n", encoding="utf8")
            print(t, trial, report["total_rays"], report["kernel_s"], report["wall_s"], flush=True)


if __name__ == "__main__":
    main()
