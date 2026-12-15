"""E45 refinement must preserve partial foreground, statuses and linear units."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import sys
import numpy as np
from experiments.binary_black_hole.production_aa import run as aa


class ProductionAA(unittest.TestCase):
    def test_sparse_triggers(self):
        status = np.ones((2, 8))
        status[:, 1] = 0
        rgb = np.zeros((2, 8, 3))
        rgb[:, 4] = 1
        xyz = np.zeros_like(rgb)
        xyz[:, 7] = 2
        np.testing.assert_array_equal(aa.critical(rgb, status, xyz), True)
        rgb[:] = xyz[:] = 0
        np.testing.assert_array_equal(aa.critical(rgb, status, xyz)[0], [1,1,1,0,0,0,0,0])

    def test_linear_quadrature_and_independent_sky(self):
        def camera(*args, row=None, dx=0., dy=0., **kw):
            return np.full((1, 2) if row is None else row.shape, dx)
        def render(model, t, state, *args, **kwargs):
            v = np.zeros(state.shape+(18,))
            v[..., :3] = .25 + state[..., None]**2
            s = (state > 0).astype('uint8')
            if s.ndim == 2:
                s[0, 0] = 1
            return v, s, dict(kernel_s=.01)
        module = SimpleNamespace(camera=camera, background=lambda v,s: s[..., None]*.1)
        with patch.dict(sys.modules, {"experiments.binary_black_hole.film_scene": module}), \
                patch.object(aa.disk, 'render', render):
            rgb, status, frac, report = aa.render_frame(None, 450, 16)
        np.testing.assert_allclose(rgb[0,:,0], 1/3 + np.array([.06, .04]))
        np.testing.assert_array_equal(status, [[1, 0]])
        np.testing.assert_allclose(frac, [[.4, .6]])
        self.assertEqual(report["total_rays"], 10)

    def test_mig_gate(self):
        d = SimpleNamespace(vendor="NVIDIA Corporation", name="NVIDIA A100 MIG 1g.5gb",
                            global_mem_size=4864 << 20, driver_version="test")
        self.assertEqual(aa.require_mig(d)["bytes"], 4864 << 20)
        d.name = "NVIDIA A100"
        with self.assertRaises(RuntimeError):
            aa.require_mig(d)
