"""Kerr infall light-field adapters. No OpenCL import on the reference path."""
from pipelines.imaging.projection import (perspective, equirectangular, cubemap, sample_pano,
                         write_exr, read_exr, tiles)


def trace_rays(state, directions, backend="cpu", precision="fp64", **kwargs):
    """Trace local right/up/forward directions; never silently substitute CPU."""
    if backend == "cpu":
        from engines.kerr_infall.physics import trace_rays as reference
        return reference(state, directions, **kwargs)
    if backend != "opencl":
        raise ValueError("expected backend cpu or opencl")
    from .opencl.opencl import integrate
    return integrate(state, directions, precision=precision, **kwargs)
