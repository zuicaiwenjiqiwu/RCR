"""E06/E11 common-stencil refinement and optional diagnostic plot."""
from pathlib import Path
import json
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

from .compare import SAMPLE, MODELS, Candidate, Orbit
from .curvature import fields


def main(output):
    output.mkdir(parents=True, exist_ok=False)
    orbit = Orbit(SAMPLE)
    t = 875.
    x = np.linspace(-4, 4, 801)
    line = np.column_stack((x, x*0, x*0+.5))
    models = [Candidate(orbit, m) for m in MODELS]
    axis = (np.arange(12)+.5)*.5-3
    p = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    q = models[0].q(t, p)
    p = p[(q>.3) & (q<.8)]
    hs = (.04, .02, .01, .005, .0025)
    values = {(c.model, h):fields(c,t,p,h) for c in models for h in hs}
    common = np.logical_and.reduce([v[0] for v in values.values()])
    report = dict(count=int(common.sum()), steps=hs, p95={})
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.4), layout="constrained",
                            gridspec_kw={"width_ratios":[1.15,1.3,1]})
    q = models[0].q(t, line)
    for c, color, name in zip(models, ["#5b6579", "#007d76", "#bd4a18"],
                              ["SKS", "ADM-SKS", "Hybrid"]):
        ok, v = fields(c, t, line, .0025)
        det = np.linalg.det(c.raw(t, line))
        axs[0].plot(x,det,color=color,lw=1.8,label=name)
        axs[1].semilogy(x,np.where(ok,abs(v[:,2]),np.nan),color=color,lw=1.6)
        table = [np.percentile(abs(values[c.model,h][1][common]),95,axis=0).tolist() for h in hs]
        report["p95"][name] = table
        axs[2].plot(range(len(hs)),np.array(table)[:,2],"o-",color=color)
    for ax in axs[:2]:
        ax.fill_between(x, 0, 1, where=(q>.3)&(q<.8), transform=ax.get_xaxis_transform(),
                        color="#eac764", alpha=.25, lw=0)
        ax.set_xlabel("x / M")
    axs[0].axhline(0, ls="--", color="#21262b", lw=.9)
    axs[0].legend(frameon=False)
    axs[0].set_title("Metric determinant")
    axs[1].set_title(r"Curvature  $M^2 |R^{(4)}|$")
    axs[2].set_xticks(range(len(hs)), [str(h) for h in hs], rotation=25)
    axs[2].set_xlabel("Derivative step / M")
    axs[2].set_title("Band curvature, 95th percentile")
    for ax in axs:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.23)
    fig.suptitle("t = 875 M     |     Left and center: y = 0, z = 0.5 M     |     Gold: 0.3 < Q < 0.8"
                 f"     |     Right: {common.sum()} shared 3D points", fontsize=13)
    fig.savefig(output/"curvature.png", dpi=125)
    (output/"refinement.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
