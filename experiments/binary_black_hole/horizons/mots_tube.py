"""Local continuation and tube-signature diagnostics near decreasing MOTS area."""
import argparse
import json
from pathlib import Path

import numpy as np

from engines.binary_black_hole.physics.orbit import Orbit
from .mots_branches import models, SCREEN
from .run import SAMPLE, expansion
from .spectral import grid, frame, harmonics, geometry, measure, solve
from .stability import null_energy


def local_tube(model, t, dt, seed=1.7, L=12, n=19, h=.005):
    center = np.zeros(3)
    if np.isscalar(seed):
        seed = solve(model.metric,t,center,seed,min(6,L),iterations=12)["coefficients"]
    half = solve(model.metric,t,center,seed,L,iterations=12)
    c = np.array(half["coefficients"])
    left,right = [solve(model.metric,t+sign*dt,center,c,L,iterations=12)
                  for sign in (-1,1)]
    a,b = [r["validation"]["area"] for r in (left,right)]
    z,p,w = grid(n,.625)
    y = harmonics(L,z,p)
    dt_r = y[0]@((np.array(right["coefficients"])-left["coefficients"])/(2*dt))
    j = y@c
    basis = frame(z,p)
    x,df,hess = geometry(center,basis,j)
    g = model.metric(t,x)
    df4 = np.column_stack((-dt_r, df))
    norm = np.einsum("ni,nij,nj->n", df4, np.linalg.inv(g), df4)
    tin = expansion(model.metric,t,x,-df,-hess,h=.00005)
    null = null_energy(model,t,center,c,L,n,h)
    if not null["valid"].all():
        raise ValueError("Invalid null-stress stencil on local tube")
    w = null["weights"]
    peak=max(f["validation"]["peak"] for f in (left,half,right))
    return dict(t=t, dt=dt, root_screen=bool(peak<SCREEN), theta_out_peak=peak,
                area=half["validation"]["area"], darea_dt=(b-a)/(2*dt),
                theta_in_min=float(tin.min()),theta_in_max=float(tin.max()),
                normal_sq_min=float(norm.min()),normal_sq_max=float(norm.max()),
                timelike_area_fraction=float(np.average(norm>0,weights=w)),
                negative_effective_stress_area_fraction=float(np.average(null["value"]<0,weights=w)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--times",nargs="+",type=float,default=(895.,898.,900.))
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    orbit=Orbit(SAMPLE)
    result=[]
    for name,(_,model) in models(orbit).items():
        for t in a.times:
            for dt in (.2,.1):
                try:
                    row=local_tube(model,t,dt)
                except (ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
                    row=dict(t=t,dt=dt,root_screen=False,reason=str(exc))
                row["model"]=name
                result.append(row)
            print(name,t,result[-1],flush=True)
    (a.output/"tube.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
