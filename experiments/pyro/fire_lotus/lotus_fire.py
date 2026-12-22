"""Drive the natural nine-petal burners from the approved lotus surfaces."""
import argparse
from pathlib import Path

import numpy as np

from engines.pyro.physics import SIZE
from . import lotus_shape as shape
from .nine import FPS, ease, write_sources


def layer(t, inner):
    petals = [shape.petal(t, inner, i) for i in range(3 if inner else 6)]
    return np.stack(petals) * (.644 / 1.308) + [SIZE / 2, SIZE / 2, .125]


def rates(t, core):
    # Preheat the inner cup just before release; avoid saturating the closed bud.
    inner = ease(t, shape.INNER_START - .35, shape.INNER_START + .35)
    outer = ease(t, 0., shape.OUTER_START) * (.35 + .65 * shape.phase(t, False))
    return np.array([core, .081 * inner, .272 * outer])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    assert FPS == shape.FPS
    write_sources(args.folder, .010, layer, rates, shape.FRAMES, 80, shape.FRAMES / FPS)
