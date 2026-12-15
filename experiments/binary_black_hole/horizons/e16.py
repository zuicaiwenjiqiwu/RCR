"""High-order MOTS convergence in Kerr and on two early binary slices."""
import argparse
import json
from pathlib import Path
import numpy as np

from engines.binary_black_hole.physics.candidates import Candidate
from .run import Orbit, SAMPLE, H
from .spectral import solve, measure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output/e16.json"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    orbit = Orbit(SAMPLE)
    metric = Candidate(orbit, "adm").metric
    area = 8*np.pi*orbit.mf**2*(1+np.sqrt(1-orbit.chi**2))
    data = dict(kerr_area_exact=area, kerr=[], individual={})
    t = orbit.common+5
    seed = 1.7
    for L in (4, 6, 8, 12, 16):
        fit = solve(metric, t, np.zeros(3), seed, L)
        seed = fit["coefficients"]
        fit["refined"] = measure(metric, t, np.zeros(3), L, seed, 2*(L+5)+5, H/2)
        fit["relative_area_error"] = fit["validation"]["area"]/area-1
        data["kerr"].append(fit)
        print("Kerr", L, fit["status"], fit["validation"], flush=True)
    previous = {}
    for t in (450., 451.):
        for name, (m, a, center, _) in zip("AB", orbit.bodies(t)):
            seed = previous.get(name, m+np.sqrt(m*m-a*a))
            results = []
            for L in ((4, 8, 12) if t == 450. else (12,)):
                fit = solve(metric, t, center, seed, L)
                seed = fit["coefficients"]
                results.append(fit)
                print(name, t, L, fit["status"], fit["validation"], flush=True)
            previous[name] = seed
            data["individual"][f"{name}_{int(t)}"] = results
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
