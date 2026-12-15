"""E35/E37 transfer contract and optional independent OpenCL verification."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from experiments.binary_black_hole.disk_transfer import run as disk
from experiments.binary_black_hole.round4_optics.normalized import trace


class TestDisk(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=disk.Candidate(disk.Orbit(disk.SAMPLE),"adm")

    def test_unit_camera_energy(self):
        y=disk.camera(self.model,898.,16)
        self.assertEqual(y.shape,(9,16,7))
        g=self.model.metric(898.,disk.POSITION)
        p=y[...,3:6]*np.exp(y[...,6:])
        energy_sq=np.einsum("...i,ij,...j->...",p,np.linalg.inv(g[1:,1:]),p)
        np.testing.assert_allclose(energy_sq,1.,atol=2e-14,rtol=0)

    def test_bound_and_rejection(self):
        g=np.array([1e-18,.1,2.])
        D=(1-.499)/np.sqrt(1-.499**2)
        self.assertTrue((disk.tail_bound(g,2.)>2.352*2.*D*(g/D)**4).all())
        with self.assertRaises(ValueError):
            disk.tail_bound(-g,12.)
        v=np.zeros((1,18))
        v[0,9]=1.
        with self.assertRaises(RuntimeError):
            disk.audit(v,np.array([0]),12.)

    def test_partial_light_and_nan_mask(self):
        v=np.zeros((1,2,18))
        v[0,0,:4]=[.5,.2,.1,.35]
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            disk.save(folder,v,np.array([[0,1]],np.uint8),v[...,:3],{})
            np.testing.assert_allclose(np.load(folder/"frequency_shift.npy"),[[.7,np.nan]])
            np.testing.assert_array_equal(np.load(folder/"disk_linear.npy"),v[...,:3])
            with Image.open(folder/"causal_uncertainty.png") as image:
                np.testing.assert_array_equal(np.array(image),[[255,0]])

    @unittest.skipUnless(os.getenv("RCR_BBH_OPENCL_TEST"),"explicit OpenCL device required")
    def test_two_flat_midpoints_and_transverse_doppler(self):
        # Force flat spacetime via the orbit buffer, not by editing the kernel.
        # A vertical photon is transverse to the local azimuthal flow at both events.
        table=np.zeros((5,2,8))
        state=np.array([[5.,0.,-.25,0.,0.,-1.,0.]])
        with patch.object(disk.device,"orbit_table",return_value=table):
            v,status,_=disk.render(self.model,910.,state,.5,.25,
                                   os.environ["RCR_BBH_OPENCL_TEST"],os.getenv("RCR_CL_MATCH",""),"central")
        self.assertEqual(status[0],0)
        mass=self.model.orbit.mf
        inner=3.1*mass
        g=np.sqrt(1-.72**2*mass/(5.+mass))
        ratio=np.log(5./inner)
        phases=.071*(910.-np.array([.125,.375]))
        strands=.79+.13*np.cos(10*ratio-phases)+.08*np.cos(-19*ratio+phases)
        j=.352*np.exp(-.5*(.125/(.073*5.))**2)*(inner/5.)**2*strands
        expected=.25*g**3*j  # g^4 * dℓ_e, with dℓ_e=dt/g here
        np.testing.assert_allclose(v[0,[0,3,6,9,10]],
                                   [expected.sum(),g*expected.sum(),expected.sum(),expected[1],expected[0]],
                                   rtol=2e-12,atol=0.)

    @unittest.skipUnless(os.getenv("RCR_BBH_OPENCL_TEST"),"explicit OpenCL device required")
    def test_dynamic_against_cpu(self):
        uv=disk.pixel_grid(4)
        base=trace(self.model,898.,uv,budget=52.)
        v,s,_=disk.render(self.model,898.,disk.initial(self.model,898.,uv).reshape(4,4,7),52.,.25,
                          os.environ["RCR_BBH_OPENCL_TEST"],os.getenv("RCR_CL_MATCH",""),"central",
                          radius=13.,tile=6)
        np.testing.assert_array_equal(s,base["status"])
        np.testing.assert_allclose(v[...,13:16],base["state"][...,:3],rtol=0.,atol=1e-5)
        self.assertGreater(disk.audit(v,s,52.)["unresolved_with_foreground"],0)
