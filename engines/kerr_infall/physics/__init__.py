"""Kerr infall physics. See docs/architecture/horizon/physics_validation.md for conventions."""
from .geometry import (ETA, SOLAR_TIME, christoffel, geometry, horizons, radius,
                       relative_acceleration, riemann, safety_radius, tides)
from .observer import Worldline, solve, solve_worldline
from .radiation import blackbody_rgb, doppler_factor, shift_spectrum, sky_rgb
from .rays import Status, launch, trace, trace_many, trace_rays
