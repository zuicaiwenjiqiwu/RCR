import unittest
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from engines.pyro.cli import simulate
from engines.pyro.physics import SIZE, Projection, deposit, transport
from experiments.pyro.fire_lotus.geometry import surface
from experiments.pyro.fire_lotus.render import march


class PyroTests(unittest.TestCase):
    def test_surface(self):
        np.testing.assert_allclose(surface(1.,0.,0.),[.47,.8,1.13])
        np.testing.assert_allclose(surface(1.,0.,3.),[1.25,.8,.56])
        np.testing.assert_allclose(surface(0.,0.,1.),[.28,.8,.16])

    def test_deposit(self):
        points = np.array([[.2,.65,.8],[1.2,.28,.66]])
        w = np.array([.3,.7])
        grid = deposit(points,w,16)
        self.assertAlmostEqual(grid.sum(),1.)
        for i in range(3):
            self.assertAlmostEqual((grid*(np.indices(grid.shape)[i]+.5)*SIZE/16).sum(),w@points[:,i])

    def test_projection(self):
        rng = np.random.default_rng(47)
        for n in (7,12):
            velocity = [rng.normal(size=tuple(n+(j==i) for j in range(3))) for i in range(3)]
            pre,post = Projection(n).apply(velocity)
            self.assertLess(post,pre*1.e-13)
            self.assertAlmostEqual(velocity[2][:,:,-1].sum(),0.,places=10)

    def test_translation(self):
        field = np.zeros((6,6,6))
        field[2,2,2] = 1
        out = transport(field,np.ones((7,6,6)),np.zeros((6,7,6)),np.zeros((6,6,7)),1.,-1)
        np.testing.assert_array_equal(out,np.roll(field,1,axis=0))

    def test_slab(self):
        for steps in (1,8,64):
            a = np.ones((1,1,steps))
            self.assertAlmostEqual(march(a,a,1/steps)[0,0,2],-np.expm1(-2.8)/2.8)
            self.assertAlmostEqual(march(0*a,a,1/steps)[0,0,2],1.)

    def test_cutoff(self):
        with TemporaryDirectory() as tmp:
            args = SimpleNamespace(output=Path(tmp),resolution=12,source=None,frames=3,
                                   fps=24,substeps=3,jet=0.,rate=.1,cfl=.8,cutoff=.05)
            simulate(args)
            rows = np.genfromtxt(Path(tmp)/'metrics.csv',delimiter=',',names=True)
            self.assertAlmostEqual(rows['supply'].sum(),.005)
            self.assertEqual(rows['supply'][-1],0)
            self.assertTrue(np.all(rows['emission']>0))
            self.assertTrue(np.all(rows['fuel']>=0))
