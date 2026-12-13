"""Read DES 64-pixel StarCan mosaics and paired metadata. JSON to stdout."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.stats import spearmanr


def inspect(root, folder):
    name = folder.name
    meta = root / 'star_metadata' / name
    files = sorted(folder.glob('*_star_can.fits'))
    expected = {f.stem + '_info.dat' for f in files}
    if expected != {p.name for p in meta.glob('*_star_can_info.dat')}:
        raise ValueError(f'{name}: metadata file mismatch')
    ccds = {}
    rows, counts = [], []
    header_keys = set()
    keys = set()
    y, x = np.indices((64, 64))
    radius2 = (x-31.5)**2 + (y-31.5)**2
    aperture = radius2 < 10**2
    for path in files:
        ccd = int(path.stem.split('_')[-3])
        dat = meta / (path.stem + '_info.dat')
        with dat.open() as f:
            if f.readline().split() != ['ig', 'xp', 'yp', 'SNR']:
                raise ValueError(dat)
            tab = np.loadtxt(f, ndmin=2)
        n = len(tab)
        if tab.shape != (n, 4) or not np.isfinite(tab).all() or not np.array_equal(tab[:,0], np.arange(1,n+1)):
            raise ValueError(dat)
        with fits.open(path, memmap=False) as hdus:
            if len(hdus) != 1:
                raise ValueError(path)
            header_keys.update(hdus[0].header.keys())
            img = hdus[0].data
            h, w = img.shape
            tiles = img.reshape(h//64,64,w//64,64).transpose(0,2,1,3).reshape(-1,64,64)
            if not np.isfinite(tiles).all() or n>len(tiles) or not np.array_equal(
                    np.any(tiles!=0, axis=(1,2)), np.arange(len(tiles)) < n):
                raise ValueError(f'{path}: unexpected tile content')
            stamps = tiles[:n]
            bg = np.median(stamps[:,radius2>24**2], axis=1)
            counts.extend(stamps[:,aperture].sum(axis=1,dtype=float)-bg*aperture.sum())
            ccds[ccd] = dict(candidates=n, padding=len(tiles)-n)
            rows.extend(tab)
            keys.update((ccd,*row) for row in tab)
    snr = np.array(rows)[:,3]
    nums = [v['candidates'] for v in ccds.values()]
    report = dict(exposure=name, ccd_count=len(ccds), candidates=len(rows),
                  blank_slots=sum(v['padding'] for v in ccds.values()),
                  per_ccd_range=[min(nums),max(nums)], fits_keys=sorted(header_keys),
                  snr_min_median_max=np.percentile(snr,[0,50,100]).tolist(),
                  aperture_snr_spearman=float(spearmanr(counts,snr).statistic),
                  ccds=dict(sorted(ccds.items())))
    for path in root.glob('star_coordinates*/all_candidate_coordinates.csv'):
        with path.open(encoding='utf-8-sig',newline='') as f:
            exported=[(int(r['ccd']),float(r['candidate_ig']),float(r['xp_from_info']),
                       float(r['yp_from_info']),float(r['snr_from_info']))
                      for r in csv.DictReader(f) if r['exposure_name']==name]
        report['csv_rows']=len(exported)
        if exported:
            report['csv_exact_match']=len(exported)==len(rows) and set(exported)==keys
    return report


if __name__ == '__main__':
    root = Path(sys.argv[1])
    groups = sorted(p for p in root.glob('c4d_*') if p.is_dir())
    if not groups:
        raise SystemExit('No c4d_* exposure directories found')
    print(json.dumps([inspect(root,p) for p in groups],indent=2,allow_nan=False))
