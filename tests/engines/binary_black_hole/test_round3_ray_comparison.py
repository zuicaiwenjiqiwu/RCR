import unittest

import numpy as np

from experiments.binary_black_hole.round3_integration.ray_comparison import comparison, validate


def samples():
    return {"reason":np.array([[[1,0],[1,0]],[[1,2],[1,1]]]),
            "elapsed":np.array([[[.5,1.],[.5,1.]],[[.5,1.5],[.5,1.75]]]),
            "caps":np.array([10.,100.]), "budgets":np.array([1.,2.]),
            "uv":np.array([[0.,0.],[.1,0.]]), "terminal_xyz":np.zeros((2,3)),
            "frequency":np.ones(2)}


class RayComparison(unittest.TestCase):
    def test_shared_only(self):
        a,b=samples(),samples()
        b["reason"][-1,-1,-1]=2
        b["terminal_xyz"][-1]=999.
        b["terminal_xyz"][0]=2.
        r=comparison({"frozen":a,"candidate":b})
        self.assertEqual(r["shared_all_model_sphere_count"],1)
        self.assertEqual(r["models"]["candidate"]["shared_xyz_component_rms_M"],2.)

    def test_changed_terminal_rejected(self):
        a=samples()
        a["reason"][-1,-1,0]=0
        with self.assertRaisesRegex(ValueError,"terminated"):
            validate(a)
