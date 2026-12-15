"""Separate finite-stencil bias from RK4 accepted-step and chord-event sensitivity."""
import argparse
import json
from pathlib import Path

from engines.binary_black_hole.backends.opencl import normalized
from engines.binary_black_hole.physics.candidates import Candidate
from engines.binary_black_hole.physics.orbit import Orbit
from experiments.binary_black_hole.round2_optics.run import SAMPLE, pixel_grid
from experiments.binary_black_hole.round4_optics.normalized import initial
from experiments.binary_black_hole.opencl_diagnostics.run import compare


def run(device,match):
    orbit=Orbit(SAMPLE)
    out={"n":32,"time":898.,"budget":160.,"precision":"fp64","comparisons":{}}
    for start in (-8.,-12.):
        m=Candidate(orbit,"adm",start=start)
        y=initial(m,898.,pixel_grid(32))
        def trace(derivative,step=.25,stencil=1.e-4):
            return normalized.trace(m,898.,y,step=step,budget=160.,device_type=device,match=match,
                                    precision="fp64",derivative=derivative,stencil=stencil)
        base=trace("analytic")
        out["device"]=base["opencl"]["device"]
        rows=[dict(stencil=s,**compare(base,trace("central",stencil=s)))
              for s in (2.e-4,1.e-4,5.e-5,2.5e-5)]
        out["comparisons"][str(start)]={"central_vs_analytic":rows,
                                        "analytic_step_halved":compare(base,trace("analytic",.125))}
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--device",choices=("gpu","cpu"),default="gpu")
    p.add_argument("--match",default="")
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    s=json.dumps(run(a.device,a.match),indent=2,allow_nan=False)
    (a.output/"refinement.json").write_text(s+"\n",encoding="utf8")
    print(s)
