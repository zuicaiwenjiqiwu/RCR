"""E30: reproducible independent null-surface convergence diagnostics."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace


from engines.binary_black_hole.physics.candidates import Candidate
from ..horizons.continuous import trace
from ..horizons.levelset import compare
from ..horizons.run import Orbit, SAMPLE
from .solver import evolve


def study(n, extent=4., cfl=.68, reinit=0, seed_scale=1., stationary=False, quick=False):
    o = Orbit(SAMPLE)
    if stationary:
        o = SimpleNamespace(common=0., mf=o.mf, chi=o.chi)
    m = Candidate(o, 'adm').metric
    targets = [3.5] if stationary else [900., 898., 895., 890., 888., 887., 886.,
                                          885., 884.5, 884.25, 884., 883.5, 883.]
    samples = []
    for row, axis, f in evolve(m, o, targets[:1] if quick else targets,
                               n, extent, cfl, reinit, seed_scale):
        if stationary or row['t'] in (900., 898., 895., 884., 883.):
            # Deliberately keep the reference generator seed unperturbed.
            report, mesh = trace(m, o, 128, row['t'], .25)
            if report['issue'] or report['cap_intervals']:
                raise RuntimeError("incomplete generator reference")
            keep = mesh['flags'] == 0
            row['masked'] = int((~keep).sum())
            if row['closed_candidate'] and keep.any():
                row['generator_radial'] = compare(axis, f, mesh['positions'][keep])
        samples.append(row)
    return dict(stationary=stationary, topology_validated=False, samples=samples)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=Path('output/e30.json'))
    p.add_argument('--quick', action='store_true')
    p.add_argument('--case', type=int, choices=range(10))
    a = p.parse_args()
    cases = [dict(n=n, stationary=True) for n in (20, 32, 44)]
    cases += [dict(n=n) for n in (20, 26, 32)]
    cases += [dict(n=28, extent=4*27/19), dict(n=20, cfl=.34),
              dict(n=20, reinit=8), dict(n=20, seed_scale=1.01)]
    if a.case is not None:
        cases = [cases[a.case]]
    elif a.quick:
        cases = [cases[0], cases[3]]
    out = dict(sample_sha256=hashlib.sha256(SAMPLE.read_bytes()).hexdigest(), runs=[])
    a.output.parent.mkdir(parents=True, exist_ok=True)
    for params in cases:
        result = study(**params, quick=a.quick)
        out['runs'].append(result)
        print(params, result['samples'][-1], flush=True)
        a.output.write_text(json.dumps(out, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
