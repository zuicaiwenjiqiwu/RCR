"""Tiled ray evaluation for cameras and light probes."""
import numpy as np
from ..backends import trace_rays


class RayGrid:
    def __init__(self, backend, precision, jobs, options):
        self.jobs = jobs
        self.options = dict(backend=backend, precision=precision, **options)
        self.backend = backend
        self.pool = None

    def trace(self, state, d):
        if self.backend != "cpu" or d.size < 3*4096:
            return trace_rays(state, d, **self.options)
        # NumPy reference path: bound host working memory, including on Windows.
        groups = [d[j:j+max(1, 8192//d.shape[1])]
                  for j in range(0, len(d), max(1, 8192//d.shape[1]))]
        if self.jobs > 1 and self.pool is None:
            from concurrent.futures import ProcessPoolExecutor
            self.pool = ProcessPoolExecutor(max_workers=self.jobs)
        args = ((state, chunk, self.options) for chunk in groups)
        results = list(self.pool.map(_tile, args) if self.pool else map(_tile, args))
        return {k: np.concatenate([r[k] for r in results]) for k in ("status", "rgb", "null_defect", "lz_error")}

    def close(self):
        if self.pool:
            self.pool.shutdown()

def _tile(args):
    state, directions, options = args
    result = trace_rays(state, directions, **options)
    return {k: result[k] for k in ("status", "rgb", "null_defect", "lz_error")}
