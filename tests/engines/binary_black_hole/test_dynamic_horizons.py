import unittest
from types import SimpleNamespace

import numpy as np

from engines.binary_black_hole.physics.candidates import Candidate
from experiments.binary_black_hole.horizons.dynamic import common_surfaces, signed_level
from experiments.binary_black_hole.horizons.topology import (
    CROSSOVER, FOCUS, graph_components, mask_interval, mesh_edges, seed_mesh, signed_area, trace)


class DynamicHorizonTest(unittest.TestCase):
    def test_nonlocal_pair_and_fold(self):
        start, faces = seed_mesh(40)
        e = mesh_edges(faces)
        nbr = set(e[e[:,0] == 0,1])
        i = max(set(range(1,40))-nbr)
        self.assertTrue(np.all(signed_area(start,start,faces) > 0))
        new = start.copy()
        new[[0,i]] = new[[i,0]]
        flags = mask_interval(start,new,start,faces,e,signed_area(start,start,faces),.4)
        self.assertTrue(np.all(flags[[0,i]] & CROSSOVER))
        self.assertTrue(np.any(flags & FOCUS))
        self.assertEqual(graph_components(e,np.zeros(40)),[40])

    def test_static_control_has_no_artificial_split(self):
        orbit = SimpleNamespace(mf=1., chi=.5, common=10.)
        metric = Candidate(orbit,"adm").metric
        result, mesh = trace(metric, orbit, 64, .25, 1., 13.1)
        self.assertEqual(result["integration_status"],"integrated")
        self.assertEqual(result["topology_status"],"unresolved")
        self.assertFalse(result["capture_validated"])
        self.assertEqual(result["summaries"][-1]["component_sizes"],[64])
        self.assertEqual(np.count_nonzero(mesh["flags"]),0)

    def test_failed_metric_is_not_capture(self):
        orbit = SimpleNamespace(mf=1., chi=0., common=10.)
        def invalid(t,x):
            raise ValueError("synthetic failure")
        result, mesh = trace(invalid, orbit, 32, .25, 1., 13.1)
        self.assertEqual(result["integration_status"],"unresolved_integration")
        self.assertFalse(result["capture_validated"])
        self.assertEqual(len(mesh["t"]),1)
        surface = common_surfaces(invalid, orbit, [15.], [2])[0]
        self.assertEqual(surface["status"],"unresolved")
        self.assertFalse(surface["capture_validated"])
        with self.assertRaises(ValueError):
            signed_level(surface, [3.,0.,0.])

    def test_candidate_membership_is_geometry_only(self):
        orbit = SimpleNamespace(mf=1., chi=0., common=10.)
        metric = Candidate(orbit,"adm").metric
        surface = common_surfaces(metric, orbit, [15.], [2])[0]
        self.assertEqual(surface["status"],"low_residual_candidate")
        np.testing.assert_allclose(signed_level(surface,[[1,0,0],[0,0,3]]),[-1,1],
                                   atol=1e-7)
        self.assertFalse(surface["capture_validated"])
