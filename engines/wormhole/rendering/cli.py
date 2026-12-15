"""Deterministic stills for paired skies and wormhole lensing."""

import argparse
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from ..sky import Sky
from .camera import View
from .renderer import environment, wormhole
from .sampling import footprint_flags
from .diagnostics import emit, _sha

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", choices=("all", "stars", "nebula", "wormhole"), default="all")
    p.add_argument("--output", type=Path, default=Path("output/v2-stills"))
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--height", type=int, default=288)
    p.add_argument("--samples", type=int, choices=range(1, 9), default=2,
                   help="regular samples per pixel axis")
    p.add_argument("--refine", type=int, choices=range(1, 13), default=4,
                   help="samples per axis for high-warp/mixed-branch pixels, <= samples disables it")
    p.add_argument("--warp-deg", type=float, default=3.)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--catalog", type=Path, help="optional small Gaia-compatible CSV for universe +1")
    p.add_argument("--magnitude-limit", type=float, default=7.0)
    p.add_argument("--star-sigma", type=float, default=.0013, help="angular source reconstruction scale [rad]")
    p.add_argument("--l", type=float, default=1.85)
    p.add_argument("--spin", type=float, default=.12)
    p.add_argument("--beta", type=float, default=-.10, help="radial camera speed, positive outward")
    p.add_argument("--metric", choices=("teo", "ellis", "dneg"), default="teo")
    p.add_argument("--dneg-half-length", type=float, default=.5)
    p.add_argument("--dneg-width", type=float, default=.05)
    p.add_argument("--hfov", type=float, default=104., help="wormhole horizontal field of view, degrees")
    p.add_argument("--sky-fov", type=float, default=84., help="direct-sky horizontal field of view, degrees")
    p.add_argument("--yaw", type=float, default=0., help="wormhole view yaw offset from throat, degrees")
    p.add_argument("--pitch", type=float, default=1.5, help="wormhole view pitch offset, degrees")
    p.add_argument("--side", type=int, choices=(-1, 1), default=1, help="direct environment asset to show")
    p.add_argument("--radiance", choices=("rgb", "bolometric"), default="rgb",
                   help="default RGB asset radiance or optional gray g^4 sensitivity")
    p.add_argument("--exposure", type=float, default=0., help="EV, fixed within a batch")
    p.add_argument("--scientific", action="store_true", help="bypass lens PSF and glare")
    p.add_argument("--psf", action="store_false", dest="no_psf")
    p.add_argument("--no-psf", action="store_true")
    p.set_defaults(no_psf=False)
    p.add_argument("--no-nebula", action="store_true", help="remove nebula from wormhole view")
    p.add_argument("--glare", action="store_true", help="optionally include the optical scattering wing")
    p.add_argument("--diagnostics", action="store_true", help="save float HDR and ray diagnostics as NPZ")
    p.add_argument("--selection", type=Path)
    for side in ("positive", "negative"):
        p.add_argument(f"--{side}-star-fraction", type=float)
        p.add_argument(f"--{side}-nebula", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--retain-illumination", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--retain-synthetic-haze", action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args(argv)
    if not (16 <= args.width <= 1920 and 16 <= args.height <= 1080 and
            10 <= args.hfov <= 150 and 10 <= args.sky_fov <= 150 and abs(args.pitch) <= 80 and
            np.all(np.isfinite([args.l, args.spin, args.beta, args.yaw, args.warp_deg, args.exposure, args.magnitude_limit,
                                args.star_sigma, args.dneg_half_length, args.dneg_width])) and
            args.star_sigma > 0 and args.dneg_half_length >= 0 and args.dneg_width > 0 and
            abs(args.beta) < 1 and args.warp_deg > 0 and 0 <= args.seed < 2**32):
        p.error("invalid image size, field of view, exposure, seed or camera settings")
    args.output.mkdir(parents=True, exist_ok=True)
    output = args.output
    config = vars(args).copy()
    if args.selection:
        config["selection"] = {"name": args.selection.name, "sha256": _sha(args.selection)}
    del config["output"]
    del config["catalog"]
    config["catalog"] = ({"name": args.catalog.name, "sha256": _sha(args.catalog)}
                         if args.catalog else {"kind": "synthetic"})
    report = {"schema": 1, "width": args.width, "height": args.height,
              "samples_per_axis": args.samples, "config": config, "scenes": {}}
    sky = Sky(seed=args.seed, catalog=args.catalog, magnitude_limit=args.magnitude_limit,
              selection=json.loads(args.selection.read_text(encoding="utf8")) if args.selection else None,
              fractions=(args.positive_star_fraction, args.negative_star_fraction),
              nebula_sides=(args.positive_nebula,args.negative_nebula),
              illumination=args.retain_illumination, haze=args.retain_synthetic_haze)
    center = View((1, 0, 0), args.sky_fov)
    for name in ("stars", "nebula", "wormhole"):
        if args.scene not in ("all", name):
            continue
        t0 = time.monotonic()
        if name == "wormhole":
            yaw, pitch = map(math.radians, (args.yaw, args.pitch))
            front = (-math.cos(yaw)*math.cos(pitch), math.sin(yaw)*math.cos(pitch), math.sin(pitch))
            linear, stats, dbg = wormhole(sky, args, View(front, args.hfov))
        else:
            linear = environment(sky, args, center, args.side, nebula=(name == "nebula"))
            stats, dbg = {"universe": args.side}, {}
        emit(output, name, linear, args, stats, dbg)
        stats["elapsed_s"] = round(time.monotonic() - t0, 3)
        report["scenes"][name] = stats
    tmp = output / "report.json.tmp"
    tmp.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf8")
    os.replace(tmp, output / "report.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
