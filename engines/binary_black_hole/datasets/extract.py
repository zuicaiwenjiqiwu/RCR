"""Extract a small, reproducible GW150914_28 diagnostic sample (CC BY 4.0)."""
import hashlib
import io
from pathlib import Path
import sys
import tarfile

import numpy as np

SHA = "e6bbccffcda050219816889a84494b695abf055dd3743fd0b7e29d421d4164a6"


def extract(archive, output):
    import h5py

    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA:
            raise ValueError("Expected Zenodo 155394 v1 GW150914_28.tar.xz")
    tracks, horizons, waves = [], [], []
    with tarfile.open(archive, "r|xz") as tar:
        for entry in tar:
            if not entry.isfile():
                continue
            if entry.name.endswith("pt_loc..asc"):
                tracks.append(np.loadtxt(io.BytesIO(tar.extractfile(entry).read()),
                                         usecols=(8, 22, 32, 23, 33)))
            elif entry.name.endswith("qlm_scalars..asc"):
                horizons.append(np.loadtxt(io.BytesIO(tar.extractfile(entry).read()),
                                           usecols=(8, 26, 47, 68)))
            elif entry.name.endswith("mp_psi4.h5"):
                with h5py.File(io.BytesIO(tar.extractfile(entry).read())) as h:
                    waves.append(h["l2_m2_r100.00"][:])

    def ordered(parts):
        values = np.vstack(parts)
        return values[values[:, 0].argsort()]

    track, qlm, wave = map(ordered, (tracks, horizons, waves))
    t = track[:, 0]
    # ASCII Carpet time is rounded to 15 significant digits, HDF5 is binary64.
    if not (np.array_equal(t, qlm[:, 0]) and len(t) == len(wave)
            and np.allclose(t, wave[:, 0], rtol=6e-15, atol=1e-14)
            and np.all(np.diff(t) > 0)):
        raise ValueError("Different diagnostic time grids")
    active = qlm[:, 1] > 0
    common = t[active][0]
    # Preserve the late plunge at native cadence, decimate early coordinates only.
    keep = (t <= common + 10) & ((np.arange(len(t)) % 8 == 0) | (t > 800))
    with output.open("xb") as stream:
        np.savez_compressed(stream, track=track[keep], psi4=wave,
                            horizon=qlm[[np.flatnonzero(active)[0], -1]], source=SHA)


if __name__ == "__main__":
    extract(Path(sys.argv[1]), Path(sys.argv[2]))
