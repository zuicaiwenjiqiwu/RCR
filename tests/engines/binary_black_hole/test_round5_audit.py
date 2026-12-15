import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
try:
    from PIL import Image
except ImportError:  # E37 optional display dependency, not required for CPU-only BBH.
    Image = None

if Image is not None:
    from experiments.binary_black_hole.round5_integration.audit_frames import PANELS, audit_model, paired


@unittest.skipIf(Image is None, "E37 frame-audit dependency Pillow not installed")
class AuditFrameTest(unittest.TestCase):
    def case(self, path, sphere):
        path.mkdir(parents=True)
        (path/"render_validation.json").write_text(json.dumps({"fixture":True}))
        s=np.zeros((9,16),dtype=np.uint8)
        s[:sphere]=1
        for panel in PANELS:
            img=Image.fromarray(np.uint8((s!=1)*255)) if panel=="causal_uncertainty" else Image.new("RGB",(16,9))
            img.save(path/(panel+".png"))
        np.save(path/"status.npy",s)
        np.save(path/"frequency_shift.npy",np.where(s==1,1.,np.nan))
        np.save(path/"disk_linear.npy",np.linspace(0,1,s.size*3).reshape(*s.shape,3))
        return s

    def test_unequal_but_paired_rays(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            self.case(root/"450"/"v1",5)
            self.case(root/"450"/"wide",4)
            p,=paired(root,[450])
            self.assertEqual(p["common_sphere"],64)
            self.assertEqual(p["causal_unknown_either"],80)
            self.assertEqual(p["status_disagreements"],16)

    def test_no_quiet_capture_or_disappearing_uncertainty(self):
        with TemporaryDirectory() as d:
            path=Path(d)/"v1"
            s=self.case(path,4)
            Image.new("L",(16,9)).save(path/"causal_uncertainty.png")
            with self.assertRaisesRegex(ValueError,"uncertainty mask"):
                audit_model(path)
            s[0,0]=3
            np.save(path/"status.npy",s)
            with self.assertRaisesRegex(ValueError,"termination"):
                audit_model(path)
