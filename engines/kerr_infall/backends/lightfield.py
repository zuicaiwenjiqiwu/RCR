"""Compute a standalone 256×128 physical HDR probe, independent of film assets."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from PIL import Image
from . import cubemap, equirectangular, sample_pano, trace_rays, write_exr


def probe(output, backend="cpu", precision="fp64", event="horizon", faces=False):
    from engines.kerr_infall.physics import solve_worldline
    cfg = json.loads((Path(__file__).resolve().parents[1] / 'examples/probe.json').read_text())
    world = solve_worldline(**cfg["worldline"])
    tau = {"exterior": 0., "horizon": world.tau_horizon, "interior": world.tau_end}[event]
    state = world.sample(tau)
    out = Path(output) / "field" / event
    out.mkdir(parents=True, exist_ok=True)
    dirs = equirectangular(256, 128)
    start = perf_counter()
    rows = [trace_rays(state, d, backend=backend, precision=precision, **cfg["rays"])
            for d in np.array_split(dirs, 4)]  # Same global pixel centres on all tiles.
    elapsed = perf_counter()-start
    rgb, status, steps = [np.concatenate([row[k] for row in rows]) for k in ("rgb","status","steps")]
    write_exr(out / "field.exr", rgb)
    if faces:
        for name, d in cubemap(64).items():
            write_exr(out / f"{name}.exr", sample_pano(rgb, d))
    Image.fromarray(status.astype(np.uint8)).save(out / "status.png")
    summary = dict(backend=backend, precision=precision, event=event, radius=state["radius"],
                   width=256, height=128, trace_s=elapsed, steps_mean=float(steps.mean()),
                   steps_max=int(steps.max()), status_counts=np.bincount(status.ravel(),minlength=6).tolist(),
                   failed_rays=int((status>=4).sum()), opencl=[row.get("opencl") for row in rows])
    (out / "field.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf8")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--backend", choices=["cpu","opencl"], default="cpu")
    p.add_argument("--precision", choices=["fp64","mixed","fp32"], default="fp64")
    p.add_argument("--event", choices=["exterior","horizon","interior"], default="horizon")
    p.add_argument("--faces", action="store_true")
    args = p.parse_args()
    if args.backend == "cpu" and args.precision != "fp64":
        p.error("reference CPU is FP64 only")
    summary = probe(**vars(args))
    print(json.dumps(summary, indent=2))
    raise SystemExit(1 if summary["failed_rays"] else 0)
