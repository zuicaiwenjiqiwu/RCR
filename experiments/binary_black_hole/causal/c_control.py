"""Same-event strong-field control against the archived C library without HDF dependencies."""
import ctypes
import json
from pathlib import Path
import sys
import numpy as np

from .compare import Candidate, Orbit, SAMPLE
from engines.binary_black_hole.physics.orbit import blend


def run(folder):
    o = Orbit(SAMPLE)
    evaluate = ctypes.CDLL(str(folder / ("reference.dll" if sys.platform=="win32" else "reference.so"))).evaluate
    evaluate.argtypes = [np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")]*3
    evaluate.restype = None
    rows = []
    axis = (np.arange(64)+.5)/8-4
    for t in (450,800,875,890,895):
        w = blend((t-o.common+8)/11)
        bodies = o.bodies(t)
        x = np.stack([(1-w)*b[2] for b in bodies])
        v = np.stack([(1-w)*b[3] for b in bodies])
        a = np.array([[0,0,(1-w)*b[1]+w*o.mf*o.chi] for b in bodies])
        m = [(1-w)*b[0]+w*o.mf/2 for b in bodies]
        state = np.r_[x.ravel(),v.ravel(),a.ravel(),m]
        plane = np.stack(np.meshgrid(axis,axis,[.125,.5]),axis=-1).reshape(-1,3)
        points = np.vstack([x.mean(0),plane])
        # Outside both author cutoffs even before planar Lorentz contraction.
        keep = np.all(np.linalg.norm(points[:,None]-x,axis=2)>abs(a[:,2]),axis=1)
        ref = np.empty((keep.sum(),4,4))
        for point,g in zip(points[keep],ref):
            evaluate(np.r_[float(t),point],g,state)
        py = Candidate(o).raw(t,points[keep])
        det = np.linalg.det(ref)
        rows.append(dict(t=t,used=len(ref), excluded=int((~keep).sum()),
                         midpoint_det=det[0] if keep[0] else None, invalid=int((det>=0).sum()),
                         sign_disagreements=int(((det>=0)!=(np.linalg.det(py)>=0)).sum()),
                         max_abs=float(abs(ref-py).max())))
    return rows


if __name__ == "__main__":
    rows = run(Path(sys.argv[1]).resolve())
    with Path(sys.argv[2]).open("x") as f:
        json.dump(rows,f,indent=2,allow_nan=False)
