import argparse
import json
from pathlib import Path

import numpy as np

from .datasets.extract import SHA
from .physics.metric import metric, signature_scan
from .physics.orbit import Orbit, START, END, MATCH, blend
from .physics.ray import trace


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sample", required=True, type=Path)
    parser.add_argument("--time", type=float, default=903.)
    parser.add_argument("--duration", type=float, default=16.)
    parser.add_argument("--steps", type=int, default=128)
    args = parser.parse_args()
    if args.steps < 4 or args.steps % 4:
        parser.error("steps must be a positive multiple of four")
    orbit = Orbit(args.sample)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for t in np.arange(-1000., orbit.common+3, 1.):
        bodies = orbit.bodies(t)
        rows.append([t, *bodies[0][2][:2], *bodies[1][2][:2],
                     blend((t-START)/(END-START)), blend((t-orbit.common+8)/11)])
    np.savetxt(out/"orbit.csv", rows, delimiter=",", comments="",
               header="t,x1,y1,x2,y2,nr_weight,remnant_weight")
    np.savetxt(out/"psi4_22.csv", orbit.psi4, delimiter=",", comments="",
               header="t_extraction,real,imag")
    wave = orbit.psi4
    clean = wave[wave[:, 0] > 300]
    peak = clean[np.argmax(np.linalg.norm(clean[:, 1:], axis=1)), 0]
    mismatch = np.array([orbit.pn_polar(t)-orbit.nr(t)
                         for t in np.linspace(START, END, 201)])
    runs = []
    for steps in (args.steps//4, args.steps//2, args.steps):
        ray, ortho = trace(orbit, args.time, args.duration, steps)
        runs.append(dict(steps=steps, max_null=float(ray[:, -1].max()),
                         end_xyz=ray[-1, 1:4].tolist(), delta_pt=ray[-1, 4]-ray[0, 4]))
    np.savetxt(out/"ray.csv", ray, delimiter=",", comments="",
               header="t,x,y,z,p_t,p_x,p_y,p_z,eulerian_energy,null_residual")
    grid = np.array([[8., 0., 2.], [-8., 2., 0.], [0., 0., 10.]])
    inverse_error = 0.
    for t in (-500, START, MATCH, END, orbit.common, orbit.common+20):
        g = metric(orbit, t, grid)
        inverse_error = max(inverse_error, np.max(abs(g @ np.linalg.inv(g)-np.eye(4))))
    result = dict(model="ET GW150914_28 + TaylorT4 1.5PN + approximate boosted SKS",
                  source_sha256=SHA, precision="CPU FP64", common_first_sample=orbit.common,
                  final_mass=orbit.mf, final_chi=orbit.chi, psi4_22_r100_peak_after_300=peak,
                  max_radius_difference=float(abs(mismatch[:, 0]).max()),
                  max_phase_difference_rad=float(abs(mismatch[:, 1]).max()),
                  max_inverse_residual=inverse_error, tetrad_residual=ortho,
                  termination="segment_end_unclassified", convergence=runs,
                  signature_scan=signature_scan(orbit),
                  ray_targets_met=bool(runs[-1]["max_null"] < 1e-7 and ortho < 1e-8))
    (out/"validation.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n",
                                       encoding="utf8")


if __name__ == "__main__":
    main()
