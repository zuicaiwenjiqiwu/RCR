"""Grouped fuel rates, nine-petal geometry and numerical regressions."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from engines.pyro.cli import interpolate, source_data
from engines.pyro.physics import SIZE, deposit
from experiments.pyro.fire_lotus.nine import heart, layer, rates
from experiments.pyro.fire_lotus.nine_render import camera


class GroupTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/'source.npz'
        self.fields = dict(times=[0.,1.],points=[[[.3,.6,.8],[.4,.7,.8],[1.,1.,1.]]]*2,
                           weights=[[.125,.375,.5]]*2,tangent=[[[0.,0.,1.]]*3]*2)

    def test_independent_rates(self):
        for on in (0.,1.):
            np.savez(self.path,**self.fields,group_ends=[2,3],group_gain=[[on,.2],[on,.6]])
            _,w,_ = interpolate(source_data(self.path,1.),.25,.76)
            self.assertAlmostEqual(w[:2].sum(),on)
            self.assertAlmostEqual(w[2],.3)

    def test_bad_group_data(self):
        for ends,gain in [([1,2],[[0.,1.]]*2),([3,3],[[1.,1.]]*2),
                          ([3],[[np.nan]]*2),([3],[[-1.]]*2),([3],[[1.]])]:
            np.savez(self.path,**self.fields,group_ends=ends,group_gain=gain)
            with self.assertRaises(ValueError):
                source_data(self.path,1.)
        np.savez(self.path,**self.fields,group_ends=[3])
        with self.assertRaises(ValueError):
            source_data(self.path,1.)

    def test_old_source(self):
        np.savez(self.path,**self.fields)
        data = source_data(self.path,1.)
        self.assertEqual(len(data),4)
        self.assertAlmostEqual(interpolate(data,.1,1.)[1].sum(),1.)

    def test_compiled_splat(self):
        rng = np.random.default_rng(361)
        p = rng.uniform(-.1,SIZE+.1,(21000,3))
        w = rng.standard_normal(len(p))
        for axis in (None,0,1,2):
            result = deposit(p,w,29,axis)
            # Padding with zero weight admits a small exact NumPy reference.
            ref = deposit(p[:18000],w[:18000],29,axis)
            padded = w.copy()
            padded[18000:] = 0.
            np.testing.assert_array_equal(ref,deposit(p,padded,29,axis))
            self.assertTrue(np.isfinite(result).all())


class NineTests(unittest.TestCase):
    def test_sequence(self):
        early = layer(0.,True)
        self.assertEqual(early.shape[0],3)
        self.assertEqual(layer(0.,False).shape[0],6)
        self.assertFalse(np.allclose(early,layer(1.,True)))
        np.testing.assert_array_equal(layer(1.375,True),layer(4.,True))
        np.testing.assert_array_equal(layer(1.5,False),layer(0.,False))
        np.testing.assert_array_equal(layer(2.875,False),layer(4.,False))
        np.testing.assert_array_equal(rates(0.,.01),[.01,0.,0.])
        np.testing.assert_array_equal(rates(1.,.01),[.01,.081,0.])
        np.testing.assert_array_equal(rates(3.,0.),[0.,.081,.272])

    def test_tip_angles(self):
        for inner,count in ((True,3),(False,6)):
            mesh = layer(3.,inner)
            tips = mesh[:,-1,0,:2]-.8
            angle = np.unwrap(np.arctan2(tips[:,1],tips[:,0]))
            np.testing.assert_allclose(np.diff(angle),2*np.pi/count)
            self.assertAlmostEqual(angle[0],np.pi/2+(0. if inner else np.pi/6))

    def test_heart(self):
        p,w,d = heart()
        self.assertAlmostEqual(w.sum(),1.)
        self.assertLessEqual(np.linalg.norm(p[:,:2]-.8,axis=1).max(),.076)
        self.assertTrue((d[:,2]>0).all())
        np.testing.assert_allclose(np.linalg.norm(d,axis=1),1.)

    def test_cameras(self):
        for i in (0,36,69,95):
            for name in ('front','bloom','zenith'):
                basis,_,_ = camera(i,name)
                np.testing.assert_allclose(basis.T@basis,np.eye(3),atol=1.e-14)
                self.assertAlmostEqual(np.linalg.det(basis),-1.)
