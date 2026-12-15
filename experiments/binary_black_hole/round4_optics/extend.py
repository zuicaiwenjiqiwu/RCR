"""Optional 320M stress run only on the original E24 high-cap unresolved set."""
import argparse
import json
from pathlib import Path
import numpy as np
from .run import configurations, Orbit, SAMPLE, TIME, Reason, UV, trace


def extend(out, step=.25):
    with np.load(out / "budget_frozen.npz") as f:
        mask = f["reason"][-1, -1] == Reason.MOMENTUM_GUARD
    data = trace(configurations(Orbit(SAMPLE))["frozen"], TIME, UV[mask], budget=320., step=step)
    a = dict(budget=320., step=step, min_elapsed=data["elapsed"].min(),
             statuses={str(k):int(v) for k,v in zip(*np.unique(data["status"],return_counts=True))},
             log_energy_min_median_max=np.nanpercentile(data["log_energy"], [0, 50, 100]).tolist(),
             peak_q_drift=data["peak_q_drift"].max())
    (out / f"extended_{step}.json").write_text(json.dumps(a, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--step", type=float, default=.25)
    args = parser.parse_args()
    extend(args.output, args.step)
