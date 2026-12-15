"""Read pinned public samples. No simulation, interpolation or ray tracing."""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import platform
import struct
from urllib.request import Request, urlopen
import zipfile
import zlib

import h5py
import numpy as np

REV = "67948a42106afff79e2a5c1367d44f9e7c49c14e"
BASE = f"https://huggingface.co/datasets/bekaertruben/grteclyn_bbh/resolve/{REV}/"
METRIC = BASE + "dataset_metric_f32.npz"
SOURCES = {
    "coords": (METRIC, (0, 13008090)),
    "part1": (METRIC, (13008091, 13073626)),
    "levels": (METRIC, (8755100541, 8757832087)),
    "params.txt": (BASE + "params_very_cheap.txt", None),
    "punctures.dat": (BASE + "punctures.dat", None),
    "GW150914.rpar": ("https://zenodo.org/records/155394/files/GW150914.rpar", None),
    "zip_tail": ("https://zenodo.org/records/155394/files/GW150914_28.zip",
                 (451601880, 459601879)),
}


def obtain(root, name, download):
    path = root / name
    url, span = SOURCES[name]
    if download and not path.exists():
        headers = {}
        if span:
            headers["Range"] = f"bytes={span[0]}-{span[1]}"
        with urlopen(Request(url, headers=headers), timeout=120) as response:
            total = 8757832405 if url == METRIC else 459601880
            if span and response.headers.get("Content-Range") != (
                f"bytes {span[0]}-{span[1]}/{total}"
            ):
                raise ValueError(f"Unexpected range for {name}")
            data = response.read(16_000_000)
        if len(data) == 16_000_000 or (span and len(data) != span[1]-span[0]+1):
            raise ValueError(name)
        with path.open("xb") as out:
            out.write(data)
    return path.read_bytes()


def blocks(raw, member, partial=False):
    """Iterate over flat NPY payload in a ZIP64 deflate member, bounded RAM."""
    n, extra = struct.unpack_from("<HH", raw, 26)
    if raw[:4] != b"PK\x03\x04" or raw[30:30+n] != member.encode():
        raise ValueError(member)
    decoder = zlib.decompressobj(-15)
    crc = 0
    for start in range(30+n+extra, len(raw), 8192):
        chunk = decoder.decompress(raw[start:start+8192])
        crc = zlib.crc32(chunk, crc)
        yield chunk
    if not partial and (not decoder.eof or crc != struct.unpack_from("<I", raw, 14)[0]):
        raise ValueError(f"Incomplete or corrupt member {member}")


def arrays(raw, member, shape, order, dtype, partial=False):
    chunks = blocks(raw, member, partial)
    head = io.BytesIO(next(chunks))
    fmt = np.lib.format
    if fmt.read_magic(head) != (1, 0) or fmt.read_array_header_1_0(head) != (
        shape, order, np.dtype(dtype)
    ):
        raise ValueError(member)
    rest = head.read()
    width = np.dtype(dtype).itemsize
    for chunk in chunks:
        data = rest + chunk
        end = len(data) // width * width
        yield np.frombuffer(data[:end], dtype=dtype)
        rest = data[end:]
    if rest and not partial:
        raise ValueError(member)


def inspect_zip(tail):
    # zipfile shifts offsets relative to the available suffix. Only read
    # entries wholly within it. No extraction to the filesystem.
    samples = {}
    with zipfile.ZipFile(io.BytesIO(tail)) as archive:
        names = archive.namelist()
        fields = Counter(Path(s).name.split(".")[0] for s in names if s.endswith(".h5"))
        for entry in archive.infolist():
            if entry.header_offset < 0 or not entry.filename.endswith(".h5"):
                continue
            with h5py.File(io.BytesIO(archive.read(entry)), "r") as h:
                for key, dataset in h.items():
                    if isinstance(dataset, h5py.Dataset):
                        samples[key] = dict(shape=dataset.shape,
                                            time=float(dataset.attrs["time"]),
                                            origin=dataset.attrs["origin"].tolist(),
                                            delta=dataset.attrs["delta"].tolist())
    return dict(entries=len(names), h5_fields=dict(fields), samples=samples,
                surfaces=[Path(s).name for s in names if s.endswith(".vtk")])


def inspect(files):
    count = 235726464
    times, levels = Counter(), Counter()
    bounds = [[np.inf, -np.inf] for _ in range(4)]
    offset = 0
    for block in arrays(files["coords"], "coords.npy", (count, 4), True, "<f4"):
        if not np.isfinite(block).all():
            raise ValueError("Nonfinite coordinates")
        while block.size:
            axis, pos = divmod(offset, count)
            a = block[:count-pos]
            if axis == 0:
                values, counts = np.unique(a, return_counts=True)
                times.update(dict(zip(values.tolist(), counts.tolist())))
            lo, hi = bounds[axis]
            bounds[axis] = [min(lo, float(a.min())), max(hi, float(a.max()))]
            offset += a.size
            block = block[a.size:]
    for block in arrays(files["levels"], "level.npy", (count,), False, "<i8"):
        values, counts = np.unique(block, return_counts=True)
        levels.update(dict(zip(values.tolist(), counts.tolist())))
    if offset != 4*count or sum(levels.values()) != count:
        raise ValueError("Row count mismatch")
    sample = np.concatenate(list(arrays(
        files["part1"], "g_triu.npy", (count, 10), False, "<f4", partial=True
    )))
    rows = sample[:sample.size//10*10].reshape(-1, 10)
    if not np.isfinite(rows).all():
        raise ValueError("Nonfinite metric sample")
    tracks = np.loadtxt(io.BytesIO(files["punctures.dat"]))
    if not np.isfinite(tracks).all() or not np.all(np.diff(tracks[:, 0]) > 0):
        raise ValueError("Invalid tracks")
    par = files["GW150914.rpar"].decode()
    fields = par.split("IOHDF5::out_vars", 1)[1].split('"')[1].split()
    if len(times) != len(tracks):
        raise ValueError("Track and metric time counts differ")
    return dict(et_zip=inspect_zip(files["zip_tail"]),
        bounds_txyz=bounds, times=len(times), rows_per_time=[
        min(times.values()), max(times.values())], levels=dict(levels),
        metric_sample_rows=len(rows), first_metric=rows[0].tolist(),
        tracks=len(tracks), track_endpoints=tracks[[0,-1]].tolist(),
        max_time_offset=float(np.max(np.abs(np.array(sorted(times))-tracks[:, 0]))),
        et_3d_fields=[s.split("{")[0] for s in fields if "::" in s])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    files = {name: obtain(args.directory, name, args.download) for name in SOURCES}
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    expected = Path(__file__).with_name("sha256.json")
    if json.loads(expected.read_text()) != hashes:
        raise ValueError("Sample differs from pinned SHA-256")
    print(json.dumps(dict(python=platform.python_version(), numpy=np.__version__, h5py=h5py.__version__,
                          sha256=hashes, **inspect(files)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
