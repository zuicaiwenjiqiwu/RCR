"""Standalone analytic oscillator. Copy into engines/oscillator for a smoke test."""
import argparse
import csv
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--omega", type=float, default=1.)
    parser.add_argument("--steps", type=int, default=100)
    args = parser.parse_args()
    if args.steps < 1 or args.omega <= 0 or not math.isfinite(args.omega):
        parser.error("positive steps and frequency required")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output/"states.csv").open("w", newline="", encoding="utf8") as fp:
        rows = csv.writer(fp)
        rows.writerow(["t","x","v","energy"])
        for i in range(args.steps+1):
            phase = math.tau*i/args.steps
            x, v = math.cos(phase), -args.omega*math.sin(phase)
            rows.writerow([phase/args.omega,x,v,(v*v+(args.omega*x)**2)/2])


if __name__ == "__main__":
    main()
