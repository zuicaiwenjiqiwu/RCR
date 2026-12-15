"""Plot paired Eulerian Ricci residuals with E16 candidate surface overlays."""
import argparse
import json
from pathlib import Path

import numpy as np

from ..horizons.dynamic import signed_level
from .exterior import SHARED_TIMES, TREATMENTS, validate_alignment


def plot(curvature_path, horizons_path, output, domain="bulk"):
    from matplotlib.colors import Normalize
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    curvature, horizons = [json.loads(f.read_text(encoding="utf-8"))
                           for f in (curvature_path, horizons_path)]
    validate_alignment(curvature, horizons)
    fig = Figure(figsize=(13, 4.4), layout="constrained")
    axes = fig.subplots(1, len(SHARED_TIMES), squeeze=False, sharex=True, sharey=True)
    plane = None
    for t, ax in zip(SHARED_TIMES, axes[0]):
        rows = [r for r in curvature["snapshots"] if r["time_M"] == t and r["domain"] == domain]
        surfaces = [next((r for r in horizons["surfaces"] if r["model"] == label and
                          r["t"] == t and r["status"] == "low_residual_candidate"), None)
                    for _, label, _ in TREATMENTS]
        if len(rows) != 1 or "raw" not in rows[0] or any(s is None for s in surfaces):
            ax.text(.5, .5, "No paired candidate evidence", ha="center", transform=ax.transAxes)
            continue
        raw_file = rows[0]["raw"]
        if Path(raw_file).name != raw_file:
            raise ValueError("E19 raw file must be a sibling of its report")
        with np.load(curvature_path.parent / raw_file, allow_pickle=False) as raw:
            points = raw["points"]
            label = raw["labels"].tolist()
            pair = [label.index(k) for k, _, _ in TREATMENTS]
            z = np.unique(points[:, 2])
            slice_z = z[z > 0][0]
            sl = points[:, 2] == slice_z
            pxy = points[sl]
            shape = (len(np.unique(pxy[:, 0])), len(np.unique(pxy[:, 1])))
            x, y = (pxy[:, k].reshape(shape) for k in (0, 1))
            ok = (raw["flags"][pair][:, :, sl] == 0).all(axis=(0, 1))
            a, b = raw["values"][pair][:, -1, sl, raw["columns"].tolist().index("epsilon_R")]
            use = ok & (a > 0) & (b > 0) & np.isfinite(a) & np.isfinite(b)
            ratio = np.full(len(a), np.nan)
            ratio[use] = np.log10(b[use]/a[use])
            plane = ax.pcolormesh(x, y, ratio.reshape(shape), shading="nearest",
                                  cmap="RdBu_r", norm=Normalize(-1, 1))
            for s, style in zip(surfaces, ("solid", "dashed")):
                level = signed_level(s, pxy).reshape(shape)
                if level.min() < 0 < level.max():
                    ax.contour(x, y, level, [0.], colors="black", linestyles=style, linewidths=1.2)
        ax.set(title=f"t = {t:g}M, z = {slice_z:g}M", xlabel="x / M", aspect="equal")
    if plane is None:
        raise ValueError("No paired panels to plot")
    axes[0, 0].set_ylabel("y / M")
    axes[0, -1].legend(handles=[Line2D([], [], color="black", label="Frozen MOTS candidate"),
                               Line2D([], [], color="black", linestyle="--", label="Wide MOTS candidate")],
                       fontsize=8, loc="upper right")
    fig.colorbar(plane, ax=axes.ravel(), label="log10(Ricci norm, wide / frozen)", extend="both",
                 shrink=.8)
    fig.suptitle("Paired coordinate samples | Blue: smaller residual | Contours do not certify capture")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("curvature", type=Path)
    parser.add_argument("horizons", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--domain", choices=("bulk", "core"), default="bulk")
    a = parser.parse_args()
    plot(a.curvature, a.horizons, a.output, a.domain)


if __name__ == "__main__":
    main()
