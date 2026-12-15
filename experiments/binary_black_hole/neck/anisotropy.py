"""E38: a fixed pair of traceless spatial perturbations, not a new default."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np

from engines.binary_black_hole.physics.orbit import Orbit
from engines.binary_black_hole.merger.transition import frozen_v1, BASELINE_SAMPLE_SHA256
from ..horizons.run import SAMPLE
from ..metric_corrections.model import CorrectedADM
from ..metric_corrections.run import validate, COLUMNS, STEPS
from ..metric_corrections.tube import check_tube
from ..horizons.spectral import grid, frame
from ..residuals.diagnostics import diagnostics
from ..round4_optics.normalized import trace
from ..round2_optics.run import pixel_grid


@dataclass(frozen=True)
class Axial(CorrectedADM):
    c2: float = 0.

    def __post_init__(self):
        super().__post_init__()
        if not abs(self.c2) <= .2:
            raise ValueError("pilot interval |c2| <= 0.2")

    def raw(self, t, point):
        g = super().raw(t, point)
        if not self.c2:
            return g
        a = self.c2*self.envelope(t, point)
        if not np.any(a):
            return g
        first, second = self.orbit.bodies(t)
        axis = np.asarray(first[2])-second[2]
        axis /= np.linalg.norm(axis)
        use = a.reshape(-1) != 0
        s = a.reshape(-1)[use]
        flat = g.reshape(-1, 4, 4)
        rows = flat[use]
        gamma = rows[:, 1:, 1:]
        b = rows[:, 0, 1:]
        beta = np.linalg.solve(gamma, b[..., None])[..., 0]
        alpha2 = np.sum(beta*b, axis=1)-rows[:, 0, 0]
        vals, vec = np.linalg.eigh(gamma)
        if not np.all(vals > 0) or not np.all(alpha2 > 0):
            raise ValueError("base metric outside ADM domain")
        # exp[s(dd^T-I/3)] = exp[-s/3] (I+expm1(s) dd^T).
        v = (vec @ (np.sqrt(vals)*(vec.swapaxes(-2, -1) @ axis))[..., None])[..., 0]
        new = np.exp(-s/3)[:, None, None]*(gamma + np.expm1(s)[:, None, None]
                                           * v[..., :, None]*v[..., None, :])
        cov = (new @ beta[..., None])[..., 0]
        rows[:, 1:, 1:] = new
        rows[:, 0, 1:] = rows[:, 1:, 0] = cov
        rows[:, 0, 0] = np.sum(cov*beta, axis=1)-alpha2
        flat[use] = rows
        return g


def study():
    digest = sha256(SAMPLE.read_bytes()).hexdigest()
    if digest != BASELINE_SAMPLE_SHA256:
        raise ValueError("wrong sample")
    o = Orbit(SAMPLE)
    models = {"adm-v1": frozen_v1(o), "minus": Axial(o, c2=-.1), "plus": Axial(o, c2=.1)}
    z, phi, weights = grid(10, .375)
    shell = 4.5*frame(z, phi)[:, :, 0]
    for t in (898., 895.):
        volume = validate(models, t, 1.5, 12)
        rays = {k: trace(m, t, pixel_grid(8), budget=52.) for k, m in models.items()}
        ok = np.logical_and.reduce([r["status"] == 1 for r in rays.values()])
        for k, m in models.items():
            diag = diagnostics(m, t, shell, .005)
            if diag["flags"].any() or not ok.any():
                raise ValueError("incomplete shell or no paired rays")
            row = dict(t=t, model=k, c2=getattr(m, "c2", 0.), sample_sha256=digest,
                       core=volume["models"][k]["common"], columns=COLUMNS, steps=STEPS,
                       shell_rms=np.sqrt(np.average(diag["epsilon_R"]**2, weights=weights)),
                       common=int(ok.sum()), status_changes=int((rays[k]["status"] != rays["adm-v1"]["status"]).sum()),
                       xyz_rms=np.sqrt(np.mean((rays[k]["state"][ok, :3]-rays["adm-v1"]["state"][ok, :3])**2)))
            print(t, k, row["core"]["p99"], row["shell_rms"], flush=True)
            row["tube"] = check_tube(m, t)
            yield row


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as stream:
        json.dump(list(study()), stream, indent=2, allow_nan=False)
        stream.write("\n")
