"""Offline fixtures for star photometry, optics, sky continuity and transfer."""
import tempfile
from pathlib import Path
import unittest

import numpy as np

from engines.wormhole.optics import psf_kernel, apply_psf, present
from engines.wormhole.sky import Sky, StarField, read_catalog, bake_nebula, flux, hg, slab


class TestGraphics(unittest.TestCase):
    def test_pogson_and_catalog(self):
        self.assertAlmostEqual(float(flux(-1.)/flux(4.)), 100.)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'gaia_test.csv'
            header = "source_id,ra,dec,phot_g_mean_mag,bp_rp\n"
            row = '1555555555555555555,0,0,3.0,0.5\n'
            p.write_text(header+row+'1555555555555555556,90,0,9.0,\n')
            sky = Sky(catalog=p,magnitude_limit=5.5)
            self.assertEqual(sky.fields[1].tree.n,1)
            np.testing.assert_array_equal(sky.sample([0,1.,0],1,nebula=False),0.)
            n,mag,bp = read_catalog(p,limit=10.)
            np.testing.assert_allclose(n, [[1,0,0],[0,1,0]],atol=1e-15)
            self.assertEqual(len(mag),2)
            self.assertAlmostEqual(bp[1],.8)
            for bad in (row,'2,360,10,4,0.3\n','3,0,0,nan,0.5\n'):
                p.write_text(header+row+bad)
                with self.assertRaises(ValueError):
                    read_catalog(p)

    def test_single_and_overlapping_sources(self):
        # Integrate reconstructed point flux at subpixel phases with a uniform
        # two-sample-per-axis-per-sigma grid (no gravitational lens involved).
        s=.0016
        field=StarField(np.array([[1.,0.,0.]]), np.array([2.]),np.array([.8]))
        crowd=StarField(np.tile([1.,0.,0.],(3,1)),np.full(3,2.),np.full(3,.8))
        totals=[]
        for offset in (0.,.25,.5,.75):
            v,u=np.mgrid[-14:15,-14:15].astype(float)*s/2
            u+=offset*s/2
            n=np.stack([np.ones_like(u),u,v],axis=-1).reshape(-1,3)
            n/=np.linalg.norm(n,axis=1,keepdims=True)
            solid_angle=(s/2)**2/(1+u*u+v*v)**1.5
            a=field.sample(n,s)
            np.testing.assert_allclose(crowd.sample(n,s),3*a,rtol=2e-6)
            totals.append(np.sum(a*solid_angle.reshape(-1,1),axis=0))
        np.testing.assert_allclose(totals,np.broadcast_to(field.rgb[0],(4,3)),rtol=.005)
        self.assertLess(np.max(np.ptp(totals,axis=0)/field.rgb[0]),.01)

    def test_linear_response_and_sensor_boundary(self):
        for kind in ('gaussian','moffat','mixed'):
            self.assertLess(abs(psf_kernel(kind=kind).sum()-1.),.001)
        x=np.zeros((129,129,3),np.float32)
        self.assertFalse(apply_psf(x).any())
        x[64,64]=[2,1,.4]
        y=apply_psf(x)
        np.testing.assert_allclose(y.sum(axis=(0,1),dtype=float),x[64,64],rtol=.005)
        self.assertLess(apply_psf(np.roll(x,-64,axis=0)).sum(),x.sum())
        np.testing.assert_allclose(apply_psf(np.ones_like(x))[50:-50,50:-50],1.,atol=1e-6)
        self.assertFalse(present(x,scientific=True)[64,63].any())
        with self.assertRaises(ValueError):
            apply_psf(-x)

    def test_transfer_analytic_and_discretized(self):
        for j,a in ((.3,0.),(.3,1e-14),(0.,2.),(.45,.8)):
            segment,T=slab(j,a,2.)
            self.assertAlmostEqual(T,float(np.exp(-a*2.)))
            truth=2.*j if a==0 else j/a*-np.expm1(-a*2.)
            self.assertAlmostEqual(segment,truth)
            h,t=slab(j,a,.1)
            self.assertAlmostEqual(sum(h*t**k for k in range(20)),segment)
        for g in (-.4,0.,.65):
            mu=np.linspace(-1.,1.,12001)
            self.assertAlmostEqual(2*np.pi*np.trapezoid(hg(mu,g),mu),1.,places=5)
        self.assertGreater(hg(1.),hg(-1.))

    def test_two_skies_continuity_and_determinism(self):
        sky=Sky(seed=42,atlas_width=112)
        n=np.array([[1.,.2,.1],[-1.,1e-6,0.],[-1.,-1e-6,0.],[0.,0.,0.]])
        ids=np.array([1,1,1,0])
        a=sky.sample(n,ids)
        np.testing.assert_array_equal(a,sky.sample(n,ids))
        self.assertFalse(a[-1].any())
        self.assertEqual(sky.sample(n[:1],-1).shape,(1,3))
        np.testing.assert_allclose(a[1],a[2],atol=1e-5)
        np.testing.assert_array_equal(sky.sample(n,ids,stars=False,nebula=False),0.)
        warm,cool=(bake_nebula(42,s,112,16)[0] for s in (1,-1))
        self.assertTrue(np.isfinite(warm).all() and np.min(cool)>=0)
        self.assertGreater(warm[...,0].mean(),warm[...,2].mean())
        self.assertGreater(cool[...,2].mean(),cool[...,0].mean())
        self.assertLess(np.corrcoef(warm.mean(-1).ravel(),cool.mean(-1).ravel())[0,1],.9)
        for side in (1,-1):
            low,high=(bake_nebula(42,side,112,k)[0] for k in (32,64))
            self.assertLess(np.mean(abs(low-high))/high.mean(),.01)


if __name__=="__main__":
    unittest.main()
