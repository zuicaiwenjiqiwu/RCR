"""Compare the archived C function and RCR at identical CBwaves events."""
import ctypes
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "runtime/bbh-reference/hdf")]
import h5py
from engines.binary_black_hole.physics.metric import FLAT, kerr_term


def compare(folder):
    evaluate = ctypes.CDLL(str(folder / ("reference.dll" if sys.platform == "win32" else "reference.so"))).evaluate
    evaluate.argtypes = [np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")] * 3
    evaluate.restype = None
    names = "x1 y1 z1 x2 y2 z2 vx1 vy1 vz1 vx2 vy2 vz2 a1x a1y a1z a2x a2y a2z m1_full m2_full".split()
    with h5py.File(folder / "CircularOrbit_a9_m05_sep40.h5") as data:
        t = data["t"][:]
        states = np.column_stack([data[k][:] for k in names])
        assert np.isfinite(states).all() and np.isfinite(t).all() and np.all(np.diff(t)>0)
    assert not states[:, [12,13,15,16]].any()
    points = np.random.default_rng(42).uniform(-12, 12, (64, 3))
    points[:, 2] = abs(points[:, 2]) + 1
    merger = len(t)-1000
    stats = []
    for i in [0, merger//2, int(.99*merger), int(.995*merger), merger, len(t)-1]:
        s = states[i].copy()
        ref = np.empty((len(points),4,4))
        for p, out in zip(points, ref):
            evaluate(np.r_[t[i],p], out, s)
        g = FLAT.copy()
        for j in (0,1):
            k = 3*j
            g = g + kerr_term(points,s[18+j],s[14+k],s[k:k+3],s[6+k:9+k])
        stats.append(dict(index=i,t=t[i],separation=np.linalg.norm(s[:3]-s[3:6]),
                          max_abs=float(np.max(abs(g-ref))), max_sym=float(np.max(abs(ref-ref.transpose(0,2,1)))),
                          invalid=int((np.linalg.det(ref)>=0).sum())))
    # Select by separation after the author's center interpolation.
    close = []
    axis = np.arange(-3., 3., .125) + .0625
    distances = np.linalg.norm(states[:, :3]-states[:, 3:6], axis=1)
    for separation in (5.,4.,3.,2.,1.):
        i = int(np.argmin(abs(distances-separation)))
        s = states[i].copy()
        plane = np.empty((len(axis),len(axis),4,4))
        for j,x in enumerate(axis):
            for k,y in enumerate(axis):
                evaluate(np.array([t[i],x,y,.125]), plane[j,k], s)
        det = np.linalg.det(plane)
        close.append(dict(index=i,separation=distances[i],invalid=int((det>=0).sum()),max_det=det.max()))
    s = states[-1]
    result = dict(close=close,rows=len(t), pn_rows=merger+1, Mf=sum(s[-2:]), chi=s[14]/sum(s[-2:]), samples=stats)
    report = json.dumps(result, indent=2, allow_nan=False)
    print(report)
    (folder / "comparison.json").write_text(report, encoding="utf8")


if __name__ == "__main__":
    compare(Path(sys.argv[1]).resolve())
