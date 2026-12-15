import math
import numpy as np
from dataclasses import dataclass

@dataclass(frozen=True)
class View:
    forward: tuple
    hfov: float

    def rays(self, x, y, w, h):
        forward = np.asarray(self.forward, dtype=float)
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0., 0., 1.])
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        sx = (2 * x / w - 1) * math.tan(math.radians(self.hfov) / 2)
        sy = (1 - 2 * y / h) * math.tan(math.radians(self.hfov) / 2) * h / w
        d = forward + sx[..., None] * right + sy[..., None] * up
        return d / np.linalg.norm(d, axis=-1, keepdims=True)
