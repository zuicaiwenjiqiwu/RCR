import os
import hashlib
import numpy as np
from PIL import Image
from ..optics import present

def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def emit(out, name, linear, args, stamp, diagnostics):
    if not (np.all(np.isfinite(linear)) and np.min(linear) >= 0):
        raise RuntimeError(f"{name}: invalid linear radiance")
    png = out / f"{name}.png"
    tmp = out / f"{name}.png.tmp"
    rgb = present(linear, exposure=args.exposure, psf=not args.no_psf,
                  glare=args.glare, scientific=args.scientific)
    Image.fromarray(rgb).save(tmp, format="PNG")
    os.replace(tmp, png)
    if args.diagnostics:
        np.savez_compressed(out / f"{name}.npz", linear_hdr=linear.astype(np.float32), **diagnostics)
    stamp.update({"sha256": _sha(png), "hdr_peak": float(np.max(linear)),
                  "hdr_mean": float(np.mean(linear)), "bytes": png.stat().st_size})
    print(f"{name}: {png}", flush=True)
