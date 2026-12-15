"""Held-out ET samples and diagnostics only. No missing NR metric is inferred."""
import hashlib
import io
import tarfile

import numpy as np

from engines.binary_black_hole.datasets.extract import SHA


def run(o, archive):
    if archive is None:
        raise ValueError("Pass --archive path/to/GW150914_28.tar.xz")
    with archive.open("rb") as fp:
        if hashlib.file_digest(fp, "sha256").hexdigest() != SHA:
            raise ValueError("Wrong archive")
    tracks, qlm = [], []
    with tarfile.open(archive, "r|xz") as tar:
        for entry in tar:
            if entry.name.endswith("pt_loc..asc"):
                tracks.append(np.loadtxt(io.BytesIO(tar.extractfile(entry).read()),
                                         usecols=(8, 22, 32, 23, 33)))
            if entry.name.endswith("qlm_scalars..asc"):
                qlm.append(np.loadtxt(io.BytesIO(tar.extractfile(entry).read()),
                                      usecols=(8, 26, 47, 68)))
    rows = np.vstack(tracks)
    rows = rows[rows[:, 0].argsort()]
    t = rows[:, 0]
    if len(rows) != 3088 or not np.all(np.diff(t)>0):
        raise ValueError("Expected ET v1 grid")
    # Only compare to samples excluded by datasets/extract.py.
    keep = (t <= 800) & (np.arange(len(t))%8 != 0)
    results = []
    for lo, hi in ((100, 350), (350, 550), (550, 800)):
        points = rows[keep & (t >= lo) & (t < hi)]
        ref = points[:, 1:3]-points[:, 3:5]
        model = np.array([o.relative(x)[:2] for x in points[:, 0]])
        dist = np.linalg.norm(model-ref, axis=1)
        angles = np.angle((model[:, 0]+1j*model[:, 1])/(ref[:, 0]+1j*ref[:, 1]))
        results.append(dict(interval=[lo,hi], n=len(ref), max_distance=dist.max(),
                            rms_distance=np.sqrt(np.mean(dist**2)), max_angle=abs(angles).max()))
    q = np.vstack(qlm)
    q = q[q[:, 0].argsort()]
    final_area = 8*np.pi*o.mf**2*(1+np.sqrt(1-o.chi**2))
    checks = []
    for time in (o.common, 903, 920, 950):
        t, area, j, mass = q[abs(q[:, 0]-time).argmin()]
        checks.append(dict(t=t, area=area, mass=mass, chi=j/mass**2,
                           fractional_area_offset_from_final=area/final_area-1))
    return dict(archive_sha256=SHA, held_out=results, final_kerr_area=final_area,
                third_surface=checks, nr_volume_comparison="unavailable")
