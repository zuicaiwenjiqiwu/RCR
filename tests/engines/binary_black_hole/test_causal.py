import unittest

import numpy as np

from engines.binary_black_hole.physics.candidates import Candidate
from engines.binary_black_hole.physics.orbit import Orbit
from engines.binary_black_hole.physics.metric import FLAT
from experiments.binary_black_hole.causal.compare import SAMPLE
from experiments.binary_black_hole.causal.curvature import fields
from experiments.binary_black_hole.causal.rays import rhs, Status, pencil
from experiments.binary_black_hole.horizons.run import expansion, kerr


class Flat:
    def raw(self, t, x):
        return np.broadcast_to(FLAT, x.shape[:-1]+(4,4)).copy()

    metric = raw


class Expanding(Flat):
    # At t=0 gamma=I, K_ij=-x gamma_ij; H=6 x^2, |M|=2 and R=12 x^2.
    def raw(self, t, x):
        g = super().raw(t,x)
        g[...,1:,1:] *= np.exp(2*t*x[...,0,None,None])
        return g


class CausalTest(unittest.TestCase):
    def test_projections(self):
        p = np.array([[.25,0.,0.],[-.75,.5,.1]])
        ok, data = fields(Expanding(),0.,p,.0005)
        self.assertTrue(ok.all())
        np.testing.assert_allclose(data[:,0],6*p[:,0]**2,rtol=1.e-6)
        np.testing.assert_allclose(data[:,1],2,rtol=1.e-6)
        np.testing.assert_allclose(data[:,2],12*p[:,0]**2,rtol=1.e-6)

    def test_kerr_vacuum(self):
        o = Orbit(SAMPLE)
        m = Candidate(o)
        self.assertLess(abs(expansion(m.metric,950.,*kerr(o,8))).max(),1.e-7)
        p = np.array([[2.,1.,.5]])
        err = [abs(fields(m,950.,p,h)[1][0,:3]) for h in (.04,.02,.01)]
        self.assertTrue((err[0]>3.5*err[1]).all())
        self.assertTrue((err[1]>3.5*err[2]).all())

    def test_flat_escape(self):
        result = pencil(Flat(),450.,144)
        self.assertTrue((result["status"] == Status.ESCAPED).all())
        np.testing.assert_allclose(np.linalg.norm(result["state"][:,:3],axis=1),10.,atol=1e-12)
        np.testing.assert_allclose(result["energy"],1.,atol=1e-14)

    def test_invalid_is_not_captured(self):
        flags = np.zeros(2,dtype=int)
        points = np.array([[.189,-.006,0.,-1.,0.,1.,0.],[10.,0.,0.,-1.,0.,1.,0.]])
        rhs(Candidate(Orbit(SAMPLE)),875.,points,flags)
        self.assertEqual(flags.tolist(),[Status.METRIC_INVALID,0])
        rhs(Flat(),-1001.,points,flags)
        self.assertEqual(flags.tolist(),[Status.METRIC_INVALID,Status.TIME_DOMAIN_EXCEEDED])
