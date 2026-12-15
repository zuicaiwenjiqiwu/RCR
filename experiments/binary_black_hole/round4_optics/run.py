"""Reproduce multi-view E29/E32 diagnostics. Paths are relative to the given output directory."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np

from engines.binary_black_hole.physics.orbit import Orbit
from experiments.binary_black_hole.round3_optics.run import SAMPLE, configurations, pixel_grid
from experiments.binary_black_hole.round3_optics.long_trace import trace_budget, Reason
from experiments.binary_black_hole.round3_optics.beam_integrals import beam_integrals
from .normalized import trace, View
from .controls import control

UV = pixel_grid(32)
ANGLES = (0, 45, 90)
NAMES = ("frozen", "wide")
TIME = 898.


def path(out, key, angle, h=.25):
    return out / f"{key}_{angle}_{h}.npz"


def measure(task):
    out, key, angle, h = task
    model = configurations(Orbit(SAMPLE))[key]
    a = trace(model, TIME, UV, azimuth=np.deg2rad(angle), step=h)
    np.savez_compressed(path(out, key, angle, h), **a)


def beam(task):
    out, name, angle, p = task
    model = View(configurations(Orbit(SAMPLE))[name], np.deg2rad(angle))
    with np.load(path(out, name, angle)) as d:
        result = beam_integrals(model, TIME, UV[p], d["elapsed"][p])
        if result["status"] == "finite_sphere":
            result["endpoint_difference_M"] = np.linalg.norm(result["xyz"]-d["state"][p][:3])
    return dict(model=name, angle=angle, ij=list(map(int, p)), **result)


def beams(out, workers):
    tasks = []
    for angle in ANGLES:
        a, b = [dict(np.load(path(out, n, angle))) for n in NAMES]
        mask = (a["status"] == 1) & (b["status"] == 1)
        # One fast and one delayed path on either side of the optical axis.
        for side in (-1, 1):
            index = np.argwhere(mask & (UV[..., 0]*side > 0))
            order = np.argsort(a["elapsed"][tuple(index.T)])
            for frac in (.2, .85):
                p = tuple(index[order[round(frac*(len(order)-1))]])
                tasks.extend((out, n, angle, p) for n in NAMES)
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(beam, tasks))
    (out / "beams.json").write_text(json.dumps(rows, indent=2, allow_nan=False)+"\n")


def compare(a, b):
    hit = (a["status"] == 1) & (b["status"] == 1)
    dist = np.linalg.norm(a["state"][..., :3] - b["state"][..., :3], axis=-1)
    return dict(common_sphere=int(hit.sum()), changed=int(np.count_nonzero(a["status"] != b["status"])),
                rms_component_M=np.sqrt(np.mean(dist[hit]**2)/3), max_distance_M=np.max(dist[hit]),
                max_frequency_delta=np.max(abs(a["frequency"][hit]-b["frequency"][hit])))


def report(out):
    from matplotlib.figure import Figure
    rows = json.loads((out/"beams.json").read_text())
    fig = Figure(figsize=(12, 8), layout="constrained")
    grid = fig.subplots(3, 4)
    data = dict(camera_time=TIME, step=.25, budget=160., field=.78, shape=list(UV.shape[:2]),
                controls=[control(s, h) for s in (0., .6) for h in (.25, .125)], views={})
    arrays = {"uv": UV}
    for angle, axes in zip(ANGLES, grid):
        a, b = [dict(np.load(path(out, name, angle))) for name in NAMES]
        view = data["views"][str(angle)] = dict(wide_vs_frozen=compare(a, b))
        for name, d in zip(NAMES, (a, b)):
            tag = f"{name}_{angle}_"
            for k in ("status", "frequency", "log_energy"):
                arrays[tag + k] = d[k]
            status = d["status"]
            view[name] = dict(counts={str(i): int((status == i).sum()) for i in (0, 1, 4, 5, 6)},
                              peak_preprojection_drift=d["peak_q_drift"].max())
            sparse = np.full(UV.shape[:2], np.nan)
            for r in rows:
                if r["model"] == name and r["angle"] == angle and r.get("endpoint_difference_M", np.inf) < .005:
                    sparse[tuple(r["ij"])] = r["j_ricci"]
            arrays[tag + "j_ricci"] = sparse
        paired = [arrays[f"{name}_{angle}_j_ricci"] for name in NAMES]
        mask = np.isfinite(paired).all(axis=0)
        view["matched_beams"] = int(mask.sum())
        view["paired_mean_JR"] = {name: x[mask].mean() if mask.any() else None for name, x in zip(NAMES, paired)}
        common = (a["status"] == 1) & (b["status"] == 1)
        delta = np.linalg.norm(a["state"][..., :3]-b["state"][..., :3], axis=-1)
        arrays[f"common_distance_{angle}"] = np.where(common, delta, np.nan)
        for ax, values, title, lo, hi in zip(
                axes, (a["status"], a["frequency"], np.where(a["status"] == 0, a["log_energy"], np.nan),
                       arrays[f"common_distance_{angle}"]),
                ("V1 status: 0 budget, 1 sphere", "V1 frequency obs/em", "V1 ln E_n at budget", "V1 - wide |dx| [M]"),
                (0., .5, 35., 0.), (1., 2.5, 55., 4.)):
            im = ax.imshow(values, interpolation="nearest", vmin=lo, vmax=hi)
            ax.set(title=title, ylabel=f"View {angle}°")
            fig.colorbar(im, ax=ax, shrink=.8)
    fig.suptitle("E32  |  898 M, 32 x 32  |  white = masked; colors clipped to shared scales")
    fig.savefig(out/"views.png", dpi=120)
    a, fine = [dict(np.load(path(out, "frozen", 0, h))) for h in (.25, .125)]
    old = dict(np.load(out/"budget_frozen.npz"))
    guard = old["reason"][-1, -1] == Reason.MOMENTUM_GUARD
    sphere = old["reason"][-1, -1] == Reason.SPHERE
    arrays["old_guard"] = guard
    data["e24"] = dict(old_guard=int(guard.sum()), old_sphere=int(sphere.sum()),
                       new_sphere_from_guard=int((guard & (a["status"] == 1)).sum()),
                       unresolved_from_guard=int((guard & (a["status"] == 0)).sum()),
                       guard_min_elapsed=a["elapsed"][guard].min(),
                       guard_log_energy_min_median_max=np.percentile(a["log_energy"][guard], [0, 50, 100]).tolist(),
                       common=compare(a, dict(status=sphere.astype(int), state=old["terminal_xyz"],
                                              frequency=old["frequency"])))
    data["halved_step"] = dict(common=compare(a, fine), max_log_energy_error_guard=np.max(abs(
        a["log_energy"][guard]-fine["log_energy"][guard])),
        max_xyz_distance_guard_M=np.linalg.norm(a["state"][guard, :3]-fine["state"][guard, :3], axis=1).max())
    (out/"summary.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    np.savez_compressed(out/"diagnostic.npz", **arrays)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--part", choices=("all", "maps", "beams", "report"), default="all")
    args = parser.parse_args()
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    if args.part in ("maps", "all"):
        with ProcessPoolExecutor(args.workers) as pool:
            jobs = [(out, k, angle, .25) for k in NAMES for angle in ANGLES]
            list(pool.map(measure, jobs + [(out, "frozen", 0, .125)]))
        old = trace_budget(configurations(Orbit(SAMPLE))["frozen"], TIME, UV)
        np.savez_compressed(out/"budget_frozen.npz", **old)
    if args.part in ("beams", "all"):
        beams(out, args.workers)
    if args.part in ("report", "all"):
        report(out)


if __name__ == "__main__":
    main()
