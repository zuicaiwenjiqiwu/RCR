import numpy as np
from dataclasses import dataclass

OK, TRAPPED, UNRESOLVED = 0, 1, 2


@dataclass
class RayResult:
    direction: np.ndarray
    universe: np.ndarray
    g: np.ndarray
    status: np.ndarray
    steps: np.ndarray  # quadrature order or scalar solver RHS evaluations
    null_error: np.ndarray
    angular_error: np.ndarray  # estimated change in cumulative angles [rad]
