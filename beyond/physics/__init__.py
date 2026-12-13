"""RCR phase II physics. See docs/phase02/physics_validation.md for conventions."""
from .geometry import (ETA, SOLAR_TIME, christoffel, geometry, horizons, radius,
                       relative_acceleration, riemann, safety_radius, tides)
from .observer import Worldline, solve, solve_worldline
