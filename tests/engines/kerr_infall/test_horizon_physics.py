"""Numerical checks; run python -m unittest discover -s tests -p test_phase02_physics.py."""
import json
import math
import shutil
import subprocess
import unittest
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
from engines.kerr_infall.physics import (ETA, SOLAR_TIME, Status, blackbody_rgb, doppler_factor, geometry,
                            horizons, launch, relative_acceleration, riemann, shift_spectrum,
                            solve_worldline, trace, trace_rays)


def directions(n=384):
    d=np.random.default_rng(0).normal(size=(n,3))
    return d/np.linalg.norm(d,axis=1,keepdims=True)


def old_backend(state,d):
    # Compare with RCR's independent separated Carter/Mino-time ray solver.
    # Pull F back through x+i y=(r+i a) exp(i psi) sin(theta).
    r,a=state['radius'],state['spin']
    psi=-math.atan(a/r)
    J=np.eye(4)
    J[1:,:]=[[0,math.cos(psi),0,0],[0,math.sin(psi),0,math.hypot(r,a)],[0,0,-r,0]]
    F=np.asarray(state['tetrad']) @ np.linalg.inv(J).T
    event=dict(a=a,X=[0,r,math.pi/2,psi],F=F.tolist())
    js="""import {traceRay} from './engines/kerr/src/physics/physics.js';
    import fs from 'node:fs';
    const {event,d}=JSON.parse(fs.readFileSync(0,'utf8'));
    console.log(JSON.stringify(d.map(v=>{
       let ray=traceRay(event,v,{step:.008,source:80});let p=ray.points.at(-1);
       return [p.r,p.theta,p.phi,ray.E];
    })))"""
    out=json.loads(subprocess.check_output(['node','--input-type=module','-e',js],
        text=True,input=json.dumps(dict(event=event,d=d.tolist())),cwd=Path(__file__).resolve().parents[3]))
    rr,theta,psi,E=np.array(out).T
    xy=(rr+1j*a)*np.sin(theta)*np.exp(1j*psi)
    xyz=np.stack([xy.real,xy.imag,rr*np.cos(theta)],axis=1)
    xyz/=np.linalg.norm(xyz,axis=1,keepdims=True)
    shift=np.zeros_like(rr)
    hit=rr>79.9
    shift[hit]=-np.sqrt(1.-2*rr[hit]/(rr[hit]**2+a*a*np.cos(theta[hit])**2))/E[hit]
    return rr,xyz,shift


class PhysicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w=solve_worldline()

    def test_geometry_and_vacuum(self):
        for a in (0.,.7,-.7):
            h=horizons(a)[0]
            for r in (8.,h,h-.03,.8):
                X=np.array([0.,np.hypot(r,a)*.8,0.,r*.6])
                g,inv,dg=geometry(X,a)
                assert_allclose(g@inv,np.eye(4),atol=5e-14)
                R=riemann(X,a)
                assert_allclose(np.einsum('ijil->jl',R),0.,atol=1e-12)
                for i in range(4):
                    actual=geometry(X+np.eye(4)[i]*1j*1.e-24,a)[0].imag/1.e-24
                    assert_allclose(actual,dg[i],atol=1e-13)

    def test_schwarzschild_radial_fall_and_tides(self):
        w=solve_worldline(spin=0.,lz=0.)
        self.assertAlmostEqual(w.tau_horizon,(8**1.5-2**1.5)*math.sqrt(2)/3,places=8)
        for t in (0.,w.tau_horizon,w.tau_end):
            s=w.sample(t)
            r=(8**1.5-1.5*math.sqrt(2.)*t)**(2/3)
            self.assertAlmostEqual(s['radius'],r,places=7)
            scale=r**-3/(SOLAR_TIME*w.mass_solar)**2
            assert_allclose(s['tidal_eigenvalues_s2'],np.array([-2,1,1])*scale,rtol=5e-8)
            assert_allclose(relative_acceleration(s,[0,0,3]),[0,0,6*scale],rtol=5e-8,atol=1e-14)

    def test_kerr_observer(self):
        w=self.w
        for t in np.linspace(0,w.tau_end,25):
            s=w.sample(t)
            self.assertLess(s['orthonormality_error'],2e-8)
            self.assertAlmostEqual(s['angular_momentum'],.5,places=7)
            self.assertAlmostEqual(s['energy'],1.,places=7)
            self.assertLess(abs(sum(s['tidal_eigenvalues_s2'])),2.e-9)
            inv=geometry(s['position'],s['spin'])[1]
            p=launch(s,directions(20))
            assert_allclose(np.einsum('ni,ij,nj->n',p,inv,p),0.,atol=6e-8)
        self.assertAlmostEqual(w.sample(w.tau_horizon)['radius'],horizons(.7)[0],places=11)
        with self.assertRaises(ValueError):
            solve_worldline(r_end=.2)
        with self.assertRaises(ValueError):
            solve_worldline(lz=30.)

    def test_sr_doppler_aberration_and_transport(self):
        v=.6
        gamma=1/math.sqrt(1.-v*v)
        p=np.array([1.,1.,0.,0.])
        self.assertAlmostEqual(doppler_factor(p,[gamma,gamma*v,0,0],[1,0,0,0]),gamma*(1.+v))
        # In the flat limit, a transverse local sightline is aberrated by -v.
        s=dict(position=[0.,1.e14,0.,0.],spin=0.,
               tetrad=[[gamma,gamma*v,0,0],[gamma*v,gamma,0,0],[0,0,1,0],[0,0,0,1]])
        photon=launch(s,[0.,1.,0.])
        self.assertAlmostEqual(photon[1]/photon[0],-v,places=11)
        self.assertAlmostEqual(shift_spectrum(lambda nu:nu*nu,5.,2.),50.)
        rgb=blackbody_rgb([3000.,6500.,10000.])
        self.assertGreater(rgb[0,0],rgb[0,2])
        self.assertGreater(rgb[2,2],rgb[2,0])

    def test_static_schwarzschild_and_status(self):
        r=8.
        alpha=math.sqrt(1.-2./r)
        s=dict(position=[0.,r,0.,0.],spin=0.,
               tetrad=[[1/alpha,0,0,0],[0,0,1,0],[0,0,0,1],[-2/r/alpha,-alpha,0,0]])
        d=np.array([[0.,0.,-1.],[0.,0.,1.]])
        res=trace_rays(s,d)
        self.assertEqual(res['status'].tolist(),[0,2])
        self.assertAlmostEqual(res['shift'][0],math.sqrt(1.-2./80)/alpha,places=12)
        self.assertTrue(res['past_horizon_guard'][1])
        short=trace(s,d[0],max_steps=1)
        self.assertEqual(short['status'],Status.MAX_STEPS)
        self.assertEqual(short['rgb'],[1.,0.,1.])
        self.assertEqual(trace(s,d[0],past_limit=.05)['status'],Status.NO_SOURCE)
        with self.assertRaises(ValueError):
            trace(s,[0,0,0])

    @unittest.skipUnless(shutil.which('node'),'Node.js not available for old backend comparison')
    def test_exterior_js(self):
        d=directions(48)
        s=self.w.sample(0.)
        r0,xyz,g=old_backend(s,d)
        cut=r0>79.9
        rays=trace_rays(s,d,step=.02,max_steps=5000)
        assert_allclose(rays['status']==0,cut)
        assert_allclose(rays['direction'][cut],xyz[cut],atol=5e-6)
        assert_allclose(rays['shift'][cut],g[cut],atol=1e-8)

    def test_horizon_continuity_and_convergence(self):
        d=directions()
        cases=[trace_rays(self.w.sample(self.w.tau_horizon+t),d) for t in (-1e-4,0.,1e-4)]
        for case in cases:
            self.assertEqual(np.count_nonzero(case['status']>=4),0)
            self.assertGreater(np.count_nonzero(case['status']==0),200)
        assert_allclose(cases[0]['status'],cases[2]['status'])
        self.assertLess(np.median(np.linalg.norm(cases[0]['direction']-cases[2]['direction'],axis=1)),.001)
        s=self.w.sample(self.w.tau_end)
        coarse=trace_rays(s,d,step=.08)
        fine=trace_rays(s,d,step=.04,max_steps=2400)
        hits=(coarse['status']==0)&(fine['status']==0)
        self.assertGreater(hits.sum(),200)
        self.assertLess(np.max(fine['null_defect'][hits]),.12*np.max(coarse['null_defect'][hits]))
        self.assertLess(np.max(fine['lz_error'][hits]),5e-7)
