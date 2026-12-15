if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import math,tempfile,unittest
try:
    from engines.kerr.backends.opencl.gpu import GPU,plan,ROOT,Path,np,subprocess
except ModuleNotFoundError as error:
    if error.name != "pyopencl":
        raise
    raise unittest.SkipTest("Kerr GPU tests require pyopencl") from error

class DeviceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        folder=Path(cls.tmp.name)
        s=folder/"sequence.json"
        c=ROOT/"engines/kerr/examples/hybrid.json"
        subprocess.run(["node",str(ROOT/"engines/kerr/cli/cli.js"),str(ROOT/"engines/kerr/examples/inclined.json"),str(s)],check=True)
        subprocess.run(["node",str(ROOT/"pipelines/hybrid/plates.js"),str(s),str(c),str(folder),"48"],check=True)
        cls.data=plan(s,c,48,48)
        cls.gpus={k:GPU(cls.data["lut"],k) for k in ["fp32","fp64"]}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_shadow_radius(self):
        # Schwarzschild stationary tetrad at r=10, in the equatorial plane.
        b=math.sqrt(.8)
        params=[b,0,0,0, 0,0,0,10, 0,-b,0,0, 0,0,10,0,
                1,0,0,0,1, 0,.1,0,1,0,1/2.00001,6,0,.075,6000,1]
        for name,g in self.gpus.items():
            lo,hi=.3,.6
            for _ in range(30):
                a=(lo+hi)/2
                params[18]=math.sin(a/2)
                params[20]=math.cos(a/2)
                _,counts,_,_=g.run(dict(p=params,width=1,height=1),0)
                if counts["sky"]:hi=a
                else:lo=a
            err=abs(lo-math.asin(3*math.sqrt(3)*b/10))
            print(name,"shadow radius error (rad)",err)
            self.assertLess(err,2e-6 if name=="fp32" else 4e-8)

    def test_linear_planes(self):
        p=self.data["frames"][0]["planes"][0]
        for name,g in self.gpus.items():
            for pano in (True,False):
                img,s,_,_=g.run(p,int(not pano),pano)
                self.assertEqual(s["samples"],s["disk"]+s["shadow"]+s["sky"])
                path=Path(self.tmp.name)/("env0.rgb" if pano else "bg0.rgb")
                cpu=np.fromfile(path,np.float32).reshape(img.shape)
                rmse=np.sqrt(np.mean((img-cpu)**2))
                print(name,path.name,"HDR RMSE",rmse)
                self.assertLess(rmse,.002 if name=="fp32" else 1e-6)

    def test_invalid_precision(self):
        with self.assertRaises(ValueError):GPU(self.data["lut"],"invalid")

if __name__=="__main__":unittest.main()
