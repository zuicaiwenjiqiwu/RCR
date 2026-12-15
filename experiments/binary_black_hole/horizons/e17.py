"""Stationary controls at multiple angular resolutions."""
import argparse
import json
from pathlib import Path

from .run import Orbit, SAMPLE
from .stationary import benchmark


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output/e17.json"))
    parser.add_argument("--nodes", type=int, nargs="+", default=[16, 32, 64])
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    orbit = Orbit(SAMPLE)
    data = []
    for n in args.nodes:
        for mass, chi in [(1., 0.), (orbit.mf, orbit.chi)]:
            result = benchmark(mass, chi, n)
            print(chi, result["per_seed"], result["exact_peak"],
                  result["final_contraction_ratios"], flush=True)
            data.append(result)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
