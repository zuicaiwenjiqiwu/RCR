"""Area convergence of the common marginal-surface candidate at ET's t_c."""
from pathlib import Path
import json
import sys
import numpy as np

from ..horizons.run import search, surface, kerr, directions
from .compare import Orbit, Candidate, SAMPLE, MODELS


def area(metric, t, geometry, n):
    # Coarea formula in background spherical coordinates (origin centered).
    p, grad, _ = geometry
    gamma = metric(t,p)[:, 1:, 1:]
    norm = np.sqrt(np.einsum('ni,nij,nj->n',grad,np.linalg.inv(gamma),grad))
    r = np.linalg.norm(p,axis=1)
    jac = np.sqrt(np.linalg.det(gamma))*norm*r**3/np.sum(p*grad,axis=1)
    weights = np.repeat(np.polynomial.legendre.leggauss(n)[1], 2*n)
    return float(weights@jac*np.pi/n)


def compare():
    o = Orbit(SAMPLE)
    t = o.common
    with np.load(SAMPLE) as data:
        reference = data["horizon"][0,1]
    exact = 8*np.pi*o.mf**2*(1+np.sqrt(1-o.chi**2))
    # kerr() parameterizes by scaled sphere, whereas the integration weights
    # below refer to true Cartesian radial directions.
    u = directions(18)
    form = kerr(o,18)[2][0]
    p = u / np.sqrt(np.sum((u@form)*u,axis=1,keepdims=True))
    check = area(Candidate(o).metric,t+5,(p,p@form,form),18)
    if abs(check/exact-1) > 1e-10:
        raise ArithmeticError("Kerr area control failed")
    rows = []
    for name in MODELS:
        model = Candidate(o,name)
        for degree in (2,4,6):
            fit = search(model.metric,t,np.zeros(3),1.8,degree)
            if "coefficients" not in fit:
                rows.append(dict(model=name,degree=degree,abort=fit["abort"]))
                continue
            values = [area(model.metric,t,surface(n,degree,np.zeros(3))(fit["coefficients"]),n)
                      for n in (12,18,24)]
            rows.append(dict(model=name,degree=degree,area=values,
                             peak=fit["validation"]["peak"], fractional_difference=values[-1]/reference-1))
    return dict(analytic_kerr=exact,numerical_kerr=check,t=t,et_area=reference,results=rows)


if __name__ == "__main__":
    with Path(sys.argv[1]).open("x") as f:
        json.dump(compare(),f,indent=2,allow_nan=False)
