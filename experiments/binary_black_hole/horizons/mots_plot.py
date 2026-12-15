"""Plot E25 candidate-only area, principal stability, and effective stress."""
import argparse
import json
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np


def plot(report, output):
    fig = Figure(figsize=(11.6,6.7),layout="constrained")
    axs = fig.subplots(2,2)
    fig.suptitle("E25 | common MOTS candidates (not capture boundaries)", fontsize=17)
    series = report["surfaces"]
    for name in dict.fromkeys(r["model"] for r in series):
        points = [r for r in sorted(series,key=lambda x:x["t"]) if r["model"]==name]
        t = [p["t"] for p in points]
        # Largest recovered root is an observed comparison only. Show all other
        # roots as markers, not implicitly stitched across time.
        data = np.full((4,len(t)), np.nan)
        for i,p in enumerate(points):
            if not p["roots"]:
                continue
            a = p["roots"][-1]
            data[:,i] = [a["validation"]["area"],
                         a.get("stability",[{}])[-1].get("eigenvalue",np.nan),
                         (a.get("null_effective_stress") or {}).get("robust_negative_fraction",np.nan),
                         a["validation"]["peak"]]
        for y, ax in zip(data,axs.flat):
            ax.plot(t,y,marker="o",markersize=3.5,label=name)
        for p in points:
            for r in p["roots"][:-1]:
                axs[0,0].scatter(p["t"],r["validation"]["area"],marker="x",color="#222")
    for ax,title,ylabel in zip(axs.flat,
            ("Largest common candidate recovered","Local slice stability; principal mode",
             "Negative outgoing effective stress","Independent angular residual"),
            ("Area / M²","M² λ","Robust negative area fraction","Max |M Θ₊|")):
        ax.set_title(title,loc="left",fontsize=11,fontweight="semibold")
        ax.set(xlabel="Coordinate time / M",ylabel=ylabel)
        ax.grid(alpha=.23)
        ax.spines[["top","right"]].set_visible(False)
    axs[0,0].legend(frameon=False,ncol=2,fontsize=8)
    axs[0,1].axhline(0,color="#555",ls="--",lw=.7)
    axs[1,0].set_ylim(-.03,1.03)
    axs[1,1].set_yscale("log")
    fig.savefig(output,dpi=150)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    plot(json.loads(a.report.read_text(encoding="utf-8")), a.output)


if __name__ == "__main__":
    main()
