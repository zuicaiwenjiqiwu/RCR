"""Independent radial audit: do tail reductions move defects into the taper?"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from engines.binary_black_hole.physics.orbit import Orbit
from engines.binary_black_hole.merger.transition import BASELINE_SAMPLE_SHA256, frozen_v1
from ..horizons.spectral import grid, frame
from ..horizons.run import SAMPLE
from ..merger.protocol import treatments
from ..residuals.diagnostics import diagnostics
from .model import CorrectedADM, Correction
from .run import HOLDOUT


def shell_audit(calibration):
    digest = sha256(SAMPLE.read_bytes()).hexdigest()
    if digest != BASELINE_SAMPLE_SHA256:
        raise ValueError("Expected the frozen E31 input")
    orbit = Orbit(SAMPLE)
    early = next(m for k, _, m in treatments(orbit) if k == "early")
    coefficients = calibration["coefficients"]
    models = {"adm-v1": frozen_v1(orbit), "early": early,
              **{k: CorrectedADM(orbit, correction=Correction(**v))
                 for k, v in coefficients.items()}}
    z, phi, weights = grid(10, .375)
    directions = frame(z, phi)[:, :, 0]
    rows = []
    for t in HOLDOUT:
        for r in (2.5, 4.5, 6.5):
            points = r*directions
            d = {name: diagnostics(model, t, points, .005) for name, model in models.items()}
            if any(v["flags"].any() for v in d.values()):
                raise ValueError("Shell audit requires all directions for all models")
            values = {}
            for name, v in d.items():
                residual = v["epsilon_R"]
                values[name] = dict(ricci_rms=float(np.sqrt(np.average(residual**2, weights=weights))),
                                    larger_count=int((residual > d["adm-v1"]["epsilon_R"]).sum()),
                                    peak=float(residual.max()))
            rows.append(dict(t=t, radius=r, models=values))
    return dict(schema="rcr.bbh.e31.shell/1", sample_sha256=digest, coefficients=coefficients,
                directions=len(weights), half_width=.005, shells=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("volume_result", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = json.loads(args.volume_result.read_text(encoding="utf-8"))
    if data["schema"] != "rcr.bbh.e31/1" or data["sample_sha256"] != BASELINE_SAMPLE_SHA256:
        parser.error("Expected E31 paired calibration report")
    report = shell_audit(data["calibration"])
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
