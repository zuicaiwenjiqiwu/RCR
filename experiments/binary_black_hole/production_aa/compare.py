"""Recompute E45 sample errors against a regular 4 by 4 per-pixel grid."""
import argparse
import json
import numpy as np

from experiments.binary_black_hole.disk_transfer import run as disk
from experiments.binary_black_hole.film_scene import camera, background
from experiments.binary_black_hole.production_aa.run import render_frame


def compare(model, t, match):
    def image(width):
        state = camera(model, t, width)
        v, s, _ = disk.render(model, t, state, 80., .125, "gpu", match, "analytic", quality="film")
        if not np.isin(s, (0, 1)).all():
            raise RuntimeError("Invalid status in comparison")
        return v[..., :3] + background(v, s)

    center = disk.srgb(image(96))
    linear, _, _, _ = render_frame(model, t, 96, match=match)
    # Filter in intensity, never in code values.
    reference = disk.srgb(image(384).reshape(54, 4, 96, 4, 3).mean(axis=(1, 3)))

    def error(im):
        err = abs(im.astype(float) - reference)
        return dict(mean=float(err.mean()), p99=float(np.percentile(err.max(axis=-1), 99)),
                    max=float(err.max()))

    return dict(center=error(center), aa=error(disk.srgb(linear)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--match", default="5060")
    args = p.parse_args()
    wide = disk.Candidate(disk.Orbit(disk.SAMPLE), "adm", start=-12.)
    print(json.dumps({t: compare(wide, t, args.match) for t in (450, 898)}, indent=2))
