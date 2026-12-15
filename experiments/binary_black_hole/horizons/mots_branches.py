"""E25 finite common-surface seed search and E27 coordinated candidate scan."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import time

import numpy as np
import scipy

from engines.binary_black_hole.physics.orbit import Orbit
from engines.binary_black_hole.physics.candidates import Candidate
from .run import H, SAMPLE
from .spectral import grid, frame, harmonics, measure, solve
from .stability import principal, null_energy
from ..merger.protocol import treatments
from ..merger.residual_scan import compare, grid as volume_grid
from ..round2_optics.diagnostic_map import ray_grid, pixel_grid
from ..round2_optics.run import summarize as optical_summary, delta as optical_delta

BRANCH_TIMES = (890., 893., 895., 896., 898., 900., 902., 905.)
OPTICS_TIMES = (895., 898., 900.)
SEEDS = (.65, 1., 1.35, 1.7, 2.15, 2.7, 3.5)
SCREEN = 1e-5
RADIAL_BOUNDS = (.08, 8.)
KEYS = ("adm-v1", "early", "staggered", "staggered-kinematic")


def models(orbit):
    return {k: (None if tr is None else {name: getattr(tr, name).__dict__ for name in
                                      ("mass", "spin", "center", "boost")} |
                {"boost_rule":tr.boost_rule}, metric)
            for k, tr, metric in treatments(orbit) if k in KEYS}


def bounded(surface):
    v=surface["validation"]
    return RADIAL_BOUNDS[0] <= v["min_radius"] <= v["max_radius"] <= RADIAL_BOUNDS[1]


def roots(metric, t, previous=(), seeds=SEEDS):
    center = np.zeros(3)
    # Coarse root rejection and deduplication keep the L=12 solves affordable.
    # This has finite basins by design, so an unfound branch is not ruled out.
    accepted, attempts, coarse_coeffs = [], [], []
    probe = harmonics(5, *grid(11, .73)[:2])[0]
    for label, seed in list(previous)+[(f"sphere:{r}", r) for r in seeds]:
        row = dict(seed=label)
        attempts.append(row)
        try:
            a = solve(metric, t, center, seed if np.isscalar(seed) else seed[:36], 5, iterations=16)
            ares = a["validation"]["peak"]
            row.update(coarse_peak=ares, coarse_status=a["status"],
                       coarse_max_radius=a["validation"]["max_radius"])
            if not bounded(a):
                row["status"] = "escaped_radius_domain"
                continue
            if ares > .15 and np.isscalar(seed):
                row["status"] = "coarse_screen"
                continue
            v = probe@a["coefficients"]
            if any(abs(v-old).max() < .04 for old in coarse_coeffs):
                row["status"] = "coarse_repeat"
                continue
            b = solve(metric, t, center, a["coefficients"], 8, iterations=13)
            # If warm start got stuck at low angular order, retry the original higher-order shape.
            if not np.isscalar(seed) and (b["validation"]["peak"] > .02 or not bounded(b)):
                seed_b = solve(metric, t, center, seed[:81], 8, iterations=13)
                if bounded(seed_b) and (not bounded(b) or
                                        seed_b["validation"]["peak"] < b["validation"]["peak"]):
                    b = seed_b
            if not bounded(b):
                row.update(status="escaped_radius_domain",
                           max_radius=b["validation"]["max_radius"])
                continue
            c = solve(metric, t, center, b["coefficients"], 12, iterations=15)
            valid = measure(metric, t, center, 12, c["coefficients"], 39, H/2)
            row.update(status="screen_failed", coarse_peak=ares, peak=valid["peak"],
                       max_radius=valid["max_radius"])
            if not bounded(c) or not bounded({"validation": valid}):
                row["status"] = "escaped_radius_domain"
                continue
            if max(c["validation"]["peak"], valid["peak"]) > SCREEN:
                continue
            row["status"] = "root"
            z, p, _ = grid(19, .41)
            check = harmonics(12,z,p)[0]
            cand = check@c["coefficients"]
            matches = [r for r in accepted if
                       np.max(abs(check@r["coefficients"]-cand)) < .002]
            if matches:
                matches[0]["seeds"].append(label)
            else:
                accepted.append(dict(coefficients=c["coefficients"], L=12, center=center.tolist(),
                                     validation=valid, seeds=[label]))
            coarse_coeffs.append(v)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            row.update(status="unresolved", reason=str(exc))
    accepted.sort(key=lambda x:x["validation"]["area"])
    check = harmonics(12,*grid(22,.28)[:2])[0]
    for i,a in enumerate(accepted):
        radii = check@a["coefficients"]
        a["encloses_all_other_sampled_roots"] = all(
            np.min(radii-check@b["coefficients"]) > .002 for j,b in enumerate(accepted) if i!=j
        )
    return attempts, accepted


def surface_study(model, t, root):
    center = np.array(root["center"])
    c = np.array(root["coefficients"])
    stability = [principal(model.metric,t,center,c,L,n,d,h)
                 for L,n,d,h in ((6,13,2e-5,H), (8,17,1e-5,H/2), (10,21,5e-6,H/4))]
    lambdas = [r["eigenvalue"] for r in stability]
    refin = abs(lambdas[-1]-lambdas[-2])
    if (all(x["one_signed"] for x in stability) and abs(lambdas[-1]) > 3*refin
            and refin <= .01*max(.01,abs(lambdas[-1]))
            and (min(lambdas)>0 or max(lambdas)<0)):
        label = "locally_stable" if lambdas[-1]>0 else "unstable"
    else:
        label = "unresolved"
    root.update(stability=stability, numeric_stability=label)
    # h and h/2 at the identical interior-free angular quadrature. A
    # conservative pointwise comparison avoids counting FD vacuum noise as NEC.
    a,b = [null_energy(model,t,center,c,12,19,h) for h in (.01,.005)]
    common=a["valid"]&b["valid"]
    va,vb=a["value"][common[a["valid"]]],b["value"][common[b["valid"]]]
    w = b["weights"][common[b["valid"]]]
    if len(w):
        error = abs(vb-va)
        root["null_effective_stress"] = dict(n=b["n"], steps=[.01,.005], n_common=len(vb),
            max_null_defect=b["max_null_defect"], area_weighted_mean=float(np.average(vb, weights=w)),
            min=float(vb.min()), max=float(vb.max()), rms=float(np.sqrt(np.average(vb**2,weights=w))),
            negative_fraction=float(np.average(vb < 0, weights=w)),
            robust_negative_fraction=float(np.average(vb < -3*error-1e-10, weights=w)),
            step_change_peak=float(error.max()), step_change_p95=float(np.percentile(error,95)))
    else:
        root["null_effective_stress"] = None


def deformation_seeds(orbit,t):
    """Elliptically deformed finite seeds aligned with the instantaneous binary."""
    a=orbit.relative(t)
    a=a/np.linalg.norm(a)
    z,p,w=grid(7)
    u=frame(z,p)[:,:,0]
    y=harmonics(2,z,p)[0]
    p2=.5*(3*(u@a)**2-1)
    return [(f"deformed:{r}:{amp}",y.T@(w*r*(1+amp*p2)))
            for r,amp in ((1.15,.45),(1.55,-.4),(1.8,.45),(2.2,.45))]


def run_surfaces(all_models,times,quick=False,deformed_orbit=None):
    rows=[]
    for model, (_, candidate) in all_models.items():
        previous = []
        for t in sorted(times,reverse=True):
            extra=(deformation_seeds(deformed_orbit,t)
                   if deformed_orbit is not None and t < deformed_orbit.common+3 else [])
            attempts, found = roots(candidate.metric,t,previous+extra,
                                    seeds=(1.,1.7,2.7) if quick else SEEDS)
            for r in found:
                try:
                    surface_study(candidate,t,r)
                except (ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
                    r.update(numeric_stability="unresolved",study_issue=str(exc))
            previous = [(f"continuation-root:{i}",r["coefficients"]) for i,r in enumerate(found)]
            rows.append(dict(model=model,t=t,attempts=attempts,roots=found))
            print(model, t, len(found), [(round(r["validation"]["area"],6), r["numeric_stability"])
                                          for r in found],flush=True)
    return rows


def sweep(all_models, orbit, quick=False):
    configs=[(k, p, m) for k,(p,m) in all_models.items()]
    configs.insert(0,("sks",None,Candidate(orbit,"sks")))
    rows=[]
    for t in OPTICS_TIMES:
        for dom,extent in (("bulk",3.),("core",1.5)):
            row,_=compare(t,volume_grid(extent,6 if quick else 12),configs)
            row["domain"]=dom
            rows.append(row)
    return rows


def optical(all_models, quick=False):
    # Same pixels and integration parameters for every window, matched
    # finite background endpoints only. Full optics is tested separately in E24/28.
    uv=pixel_grid(16 if quick else 48)
    uv=uv[len(uv)//2]
    rows=[]
    for t in OPTICS_TIMES:
        at={name:ray_grid(m,t,uv,max_step=.14,duration=52.) for name,(_,m) in all_models.items()}
        rows.append(dict(t=t,n=len(uv),duration=52.,step=.14,
                         models={name:optical_summary(v) for name,v in at.items()},
                         paired_vs_v1={name:optical_delta(at["adm-v1"],v) for name,v in at.items()}))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--part",choices=("surfaces","sweep","optical","all"),default="all")
    p.add_argument("--quick",action="store_true")
    p.add_argument("--deformed",action="store_true",help="Include four axis-aligned P2 seeds")
    p.add_argument("--times",nargs="+",type=float,default=BRANCH_TIMES)
    p.add_argument("--models",nargs="+",choices=KEYS,default=KEYS)
    a=p.parse_args()
    if not np.isfinite(a.times).all() or len(set(a.times)) != len(a.times):
        p.error("Surface times must be finite and unique")
    if len(set(a.models))!=len(a.models) or (a.part != "surfaces" and "adm-v1" not in a.models):
        p.error("Models must be unique, include adm-v1 for sweep and optics")
    a.output.mkdir(parents=True,exist_ok=False)
    orbit=Orbit(SAMPLE)
    all_models={k:v for k,v in models(orbit).items() if k in a.models}
    report=dict(schema="rcr.bbh.e25-e27/1",t_common=orbit.common,sample_sha256=sha256(SAMPLE.read_bytes()).hexdigest(),
                parameters={k:p for k,(p,_) in all_models.items()}, quick=a.quick, deformed=a.deformed,
                radial_bounds_M=RADIAL_BOUNDS, python=platform.python_version(),
                numpy=np.__version__, scipy=scipy.__version__)
    for key,fn in (("surfaces",lambda:run_surfaces(all_models,a.times,a.quick,orbit if a.deformed else None)),
                   ("sweep",lambda:sweep(all_models,orbit,a.quick)),
                   ("optical",lambda:optical(all_models,a.quick))):
        if a.part in ("all",key):
            start=time.monotonic()
            report[key]=fn()
            report.setdefault("seconds",{})[key]=time.monotonic()-start
            (a.output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
