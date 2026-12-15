"""Reproducible E13–15 field diagnostics on fixed coordinate volumes."""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import scipy

from engines.binary_black_hole.physics.candidates import Candidate
from engines.binary_black_hole.physics.orbit import Orbit, blend
from ..causal.compare import SAMPLE
from ..horizons.run import basis
from .diagnostics import diagnostics, decompose

TIMES = (450, 700, 800, 850, 875, 890, 895, 900, 910)
STEPS = (.04, .02, .01, .005, .0025)
E07 = Path(__file__).resolve().parents[1]/"results/2026-12-15/bbh-horizons/report.json"
KEYS = ("H", "momentum_norm", "R4", "epsilon_R")
MODELS = ("sks", "adm")


def exterior(o, t, p, name):
    """Diagnostic proxy only at 450; do not interpolate unresolved MOTS."""
    if t >= o.common+3:
        a = o.mf*o.chi
        rp = o.mf+np.sqrt(o.mf**2-a*a)
        outside = (p[:, 0]**2+p[:, 1]**2)/(rp**2+a**2) + (p[:, 2]/rp)**2 > 1
        return "exact_Kerr", outside
    if t == 450:
        report = json.loads(E07.read_text(encoding="utf-8"))
        if report["sample_sha256"] != hashlib.sha256(SAMPLE.read_bytes()).hexdigest():
            raise ValueError("E07 used a different sample")
        outside = np.ones(len(p), dtype=bool)
        for label in ("A450", "B450"):
            fit = report[name]["E07"][label]
            dx = p-fit["center"]
            outside &= np.linalg.norm(dx, axis=1) > basis(dx, fit["degree"])@fit["coefficients"]
        return "E07_candidate_only", outside
    return "unknown", None


def stats(values, mask):
    if not mask.any():
        return None
    w = values["volume"][mask]
    data = {k: abs(values[k][mask]) for k in KEYS}
    return dict(count=int(mask.sum()), p95={k: np.percentile(v, 95) for k, v in data.items()},
                proper_mean={k: np.average(v, weights=w) for k, v in data.items()},
                proper_p95={k: quantile(v, w) for k, v in data.items()})


def quantile(v, w):
    order = v.argsort()
    cdf = w[order].cumsum()
    return v[order[np.searchsorted(cdf, .95*cdf[-1])]]


def changes(pair, mask):
    if not mask.any():
        return None
    result = dict(count=int(mask.sum()), median_f=np.median(pair["f"][mask]))
    for k in ("H", "momentum"):
        delta = pair[k+"_change"][mask]
        result[k] = dict(improved=int((delta < 0).sum()), worsened=int((delta > 0).sum()),
                         equal=int((delta == 0).sum()))
    return result


def convergence(levels, mask):
    if not mask.any():
        return None
    # Norm of the difference, NOT difference of the norms or of percentiles.
    diffs = [np.linalg.norm(a["Ricci"][mask]-b["Ricci"][mask], axis=(1, 2))
             for a, b in zip(levels, levels[1:])]
    medians = [np.median(x) for x in diffs]
    return dict(median_Ricci_delta=medians, p95_Ricci_delta=[np.percentile(x, 95) for x in diffs],
                order_from_medians=[float(np.log2(a/b)) if a*b > 0 else None
                                    for a, b in zip(medians, medians[1:])])


def snapshot(o, t, axis, output):
    p = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    n = len(axis)
    levels = {name: [diagnostics(Candidate(o, name), t, p, h) for h in STEPS]
              for name in MODELS}
    # Equal support for convergence and the E06 reproduction; preserve separate
    # ADM-only points for Q>=1 instead of treating them as pairwise improvements.
    ok = {k: np.logical_and.reduce([v["flags"] == 0 for v in vals]) for k, vals in levels.items()}
    common = ok["sks"] & ok["adm"]
    q = Candidate(o).q(t, p)
    band = common & (q > .3) & (q < .8)
    separation = (np.linalg.norm(o.relative(t))*(1-blend((t-o.common+8)/11))
                  if t < o.common+3 else 0.)
    fine = {name: vals[-1] for name, vals in levels.items()}
    pair = decompose(fine["sks"], fine["adm"])
    report = dict(t=t, coordinate_separation=separation, common_count=int(common.sum()),
                  changes=changes(pair, common), band_changes=changes(pair, band),
                  q_ge_1_count=int((q >= 1).sum()),
                  identity_peak={key: np.max(abs(pair[key][common])) if common.any() else None
                                 for key in ("K_defect", "H_defect", "momentum_defect")})
    data = {"q": q, "common": common, **pair}
    for name, v in fine.items():
        source, outside = exterior(o, t, p, name)
        valid = v["flags"] == 0
        data[name+"_exterior"] = (np.full(len(p), -1, dtype=np.int8) if outside is None
                                   else outside.astype(np.int8))
        data.update({name+"_"+k: val for k, val in v.items()})
        data[name+"_all_flags"] = np.stack([a["flags"] for a in levels[name]], axis=1)
        data[name+"_last_Ricci_delta"] = np.linalg.norm(v["Ricci"]-levels[name][-2]["Ricci"],
                                                       axis=(1, 2))
        report[name] = dict(all_fine=stats(v, valid), common=stats(v, common), band=stats(v, band),
                            high_overlap=stats(v, common & (q >= .8)),
                            low_overlap=stats(v, common & (q <= .3)),
                            repaired_domain=stats(v, valid & (q >= 1)), exterior_source=source,
                            exterior=None if outside is None else stats(v, valid & outside),
                            invalid_counts=[int((a["flags"] != 0).sum()) for a in levels[name]],
                            convergence=convergence(levels[name], common),
                            self_convergence=convergence(levels[name], ok[name]),
                            peak_frame_defect=v["ortho_error"][valid].max() if valid.any() else None)
    np.savez_compressed(output/f"fields_{t}.npz", axis=axis, t=t, h=STEPS,
                        **{k: a.reshape(n, n, n, *a.shape[1:]) for k, a in data.items()})
    return report


def plot(output, times):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    fig, axes = plt.subplots(3, len(times), figsize=(2.35*len(times)+1, 7.7),
                             layout="constrained", squeeze=False, sharex=True, sharey=True)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#f65863")
    for col, t in enumerate(times):
        with np.load(output/f"fields_{t}.npz") as d:
            i = len(d["axis"])//2
            for row, key in enumerate(("sks_epsilon_R", "adm_epsilon_R", "adm_last_Ricci_delta")):
                z = d[key][:, :, i].T
                img = axes[row, col].imshow(np.maximum(z, 1e-8), origin="lower", extent=(-3,3,-3,3),
                                            cmap=cmap, norm=LogNorm(1e-8, 10), interpolation="nearest")
            axes[0, col].set_title(f"t = {t} M")
            axes[2, col].set_xlabel("x / M")
    for ax, label in zip(axes[:, 0], ("SKS", "ADM-SKS", "ADM step change")):
        ax.set_ylabel(label+"\ny / M")
    fig.colorbar(img, ax=axes, shrink=.86, label="Local Ricci norm or step difference (M⁻²)")
    fig.suptitle(f"Common coordinates at z = {3/(2*i):.4g} M   |   Red: invalid stencil   |   "
                 "Bottom: h = 0.005 vs 0.0025 M")
    fig.savefig(output/"residuals.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--n", type=int, default=12, help="even grid size per axis (4 to 32)")
    parser.add_argument("--times", nargs="+", type=int, choices=TIMES, default=TIMES)
    parser.add_argument("--plot", action="store_true", help="also generate a PNG (matplotlib)")
    args = parser.parse_args()
    if args.n % 2 or not 4 <= args.n <= 32 or len(set(args.times)) != len(args.times):
        parser.error("Expected even n in [4,32] and unique times")
    start = time.monotonic()
    o = Orbit(SAMPLE)
    args.output.mkdir(exist_ok=False, parents=True)
    axis = (np.arange(args.n)+.5)*6/args.n-3
    report = dict(n=args.n, box=[-3,3], steps=STEPS, start=-8, end=3, t_common=o.common,
                  precision="CPU FP64", python=platform.python_version(), numpy=np.__version__,
                  scipy=scipy.__version__, platform=platform.platform(),
                  sample_sha256=hashlib.sha256(SAMPLE.read_bytes()).hexdigest(),
                  E07_sha256=hashlib.sha256(E07.read_bytes()).hexdigest(), snapshots=[])
    for t in args.times:
        report["snapshots"].append(snapshot(o, t, axis, args.output))
        print(f"t={t} complete", flush=True)
    report["compute_and_save_s"] = time.monotonic()-start
    (args.output/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False),
                                            encoding="utf-8")
    if args.plot:
        plot(args.output, args.times)


if __name__ == "__main__":
    main()
