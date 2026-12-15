"""Inventory Zenodo 155394 v1 without unpacking the archive to disk."""
from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

import h5py
import numpy as np


def inspect(path):
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "md5").hexdigest()
    if digest != "4ea7116aaf76d08eaf5ee2c1b4742978":
        raise ValueError("Unexpected GW150914_28.tar.xz checksum")
    times = defaultdict(set)
    tracks = {}
    files = 0
    with tarfile.open(path, "r|xz") as archive:
        for entry in archive:
            if not entry.isfile():
                continue
            if entry.name.endswith("puncturetracker-pt_loc..asc"):
                raw = archive.extractfile(entry).read()
                if b"9:time" not in raw[:2048]:
                    raise ValueError("Unexpected Carpet column order")
                t = np.loadtxt(io.BytesIO(raw), usecols=8)
                tracks[entry.name] = [float(t.min()), float(t.max())]
            if not entry.name.endswith(".h5"):
                continue
            files += 1
            with h5py.File(io.BytesIO(archive.extractfile(entry).read()), "r") as h:
                for key, value in h.items():
                    if isinstance(value, h5py.Dataset) and "time" in value.attrs:
                        times[f"{key.split()[0]}_{value.ndim}D"].add(float(value.attrs["time"]))
    return dict(md5=digest, h5_files=files, tracks=tracks,
                grid_times={k: sorted(v) for k, v in sorted(times.items())})


if __name__ == "__main__":
    print(json.dumps(inspect(Path(sys.argv[1])), indent=2, allow_nan=False))
