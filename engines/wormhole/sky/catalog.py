import csv
from pathlib import Path
import numpy as np

def read_catalog(path, *, limit=7.0):
    """CSV subset from a single Gaia release: source_id,ra,dec,phot_g_mean_mag,bp_rp.

    ICRS degrees at one epoch. Do not mix photometric systems or vintages.
    IDs remain strings (int64 cannot round trip through floating point).
    Missing colour is explicitly mapped to a neutral proxy. No connection
    to a remote catalog is made. Use exact positions, no synthetic drift.
    """
    seen, records = set(), []
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            name = row["source_id"].strip()
            if not name or name in seen:
                raise ValueError("missing or duplicate source_id")
            seen.add(name)
            ra, de, mag = map(float,(row["ra"],row["dec"],row["phot_g_mean_mag"]))
            bp = float(row.get("bp_rp") or .8)
            if not np.isfinite([ra,de,mag,bp]).all() or not (0 <= ra < 360 and abs(de)<=90):
                raise ValueError("invalid photometry or coordinates")
            if mag <= limit:
                records.append((np.deg2rad(ra),np.deg2rad(de),mag,bp))
    a = np.asarray(records,dtype=float).reshape((-1,4))
    ra, de, mag, bp = a.T
    return np.column_stack((np.cos(de)*np.cos(ra), np.cos(de)*np.sin(ra), np.sin(de))), mag, bp
