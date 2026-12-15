import unittest
from types import SimpleNamespace

import numpy as np

from engines.binary_black_hole.physics.candidates import Candidate
from experiments.binary_black_hole.horizons.continuous import contacts,densify,trace
from experiments.binary_black_hole.horizons.levelset import compare,evolve
from experiments.binary_black_hole.horizons.topology import mesh_edges,seed_mesh


class EventTopologyTest(unittest.TestCase):
    def test_same_time_vertex_face_contact(self):
        old = np.array([[0,0,0],[2,0,0],[0,2,0],[.4,.4,-1]])
        new = old.copy()
        new[3,2] = 1
        faces=np.array([[0,1,2]])
        found,stat=contacts(old,new,faces,mesh_edges(faces))
        self.assertEqual([(v,f) for _,v,f in found], [(3,0)])
        self.assertAlmostEqual(found[0][0], .5, delta=1.e-12)
        self.assertFalse(stat["cap_hit"])
        # Plane crossing outside the triangle is not contact.
        old[3,1]=new[3,1]=2.
        self.assertEqual(contacts(old,new,faces,mesh_edges(faces))[0],[])
        self.assertTrue(contacts(old,new,faces,mesh_edges(faces),pair_limit=0)[1]["cap_hit"])

    def test_two_roots_with_same_endpoint_side(self):
        old = np.array([[0.,0,0],[1,0,0],[0,1,0],[0,.1,-.1875]])
        new = np.array([[0.,0,0],[1,0,1],[0,1,0],[1,.1,.8125]])
        faces = np.array([[0,1,2]])
        found, _ = contacts(old,new,faces,mesh_edges(faces))
        self.assertEqual(len(found),2)
        np.testing.assert_allclose([x[0] for x in found],[.25,.75],atol=1e-12)

    def test_densify_sphere(self):
        u,f=seed_mesh(40)
        flags=np.zeros(len(u))
        flags[0]=1
        refined=densify(u,f,flags,3)
        self.assertEqual(len(refined),43)
        np.testing.assert_allclose(np.linalg.norm(refined,axis=1),1.)
        np.testing.assert_array_equal(refined[:len(u)],u)

    def test_stationary_control(self):
        o=SimpleNamespace(common=0.,mf=1.,chi=0.)
        metric=Candidate(o,"adm").metric
        trace_result,mesh=trace(metric,o,48,4.,.25)
        self.assertEqual(trace_result["contacts"],0)
        self.assertFalse(trace_result["capture_validated"])
        self.assertEqual(trace_result["retained_components"],[48])
        errors=[]
        for n in (16,24):
            report,grid,f=evolve(metric,o,4.,n=n)
            self.assertIsNone(report["issue"])
            result=compare(grid,f,mesh["positions"])
            self.assertEqual(result["compared"],48)
            errors.append(result["rms"])
        self.assertLess(errors[1],errors[0])
        self.assertLess(errors[1],.4)
