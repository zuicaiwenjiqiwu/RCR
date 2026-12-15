"""Build a continuous reconstruction from the approved preview and two exact poses."""
import json
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator
from productions.cold_blue.rendering.cold_hpc import ANCHORS, load

# Fitted/smoothed to the preview. Aperture matches guided the dark scenes;
# matching cloud structures guided the transit. No borrowed gold/tube poses.
keys = [0,72,168,240,288,304,324,336,348,368,384,408,432,480,500,520,536,552,576,599]
poses=[
    ANCHORS[0],
    [2.90,.004,.014,-.2,1.15,104],
    [2.33,.012,.036,2.0,1.16,101],
    [1.52,.020,.058,1.7,2.05,104],
    [.76,.026,.077,0.6,2.1,115],
    [.47,.028,.090,3.0,2.4,115],
    [.15,.029,.107,2.0,2.6,121],
    [0.,.029,.120,1.5,2.7,124],
    [-.16,.029,.140,.9,2.7,116],
    [-.39,.028,.160,.4,2.6,112],
    [-.61,.027,.175,.1,2.55,105],
    [-1.10,.026,.199,-1.8,2.3,104],
    ANCHORS[432],
    [-1.99,.019,.206,5.8,4.7,100],
    [-2.08,.017,.204,34.7,3.6,100],
    [-2.17,.014,.213,109,2.1,101],
    [-2.28,.012,.226,162,0.1,99],
    [-2.43,.009,.239,176,-.75,97],
    [-2.59,.007,.250,178,-.85,96],
    [-2.75,.005,.259,178,-.85,94],
]
f = PchipInterpolator(keys, poses,axis=0)
rows = f(np.arange(600))
assert np.all(np.diff(rows[:,0])<0)
out = Path('output/cold-blue-poses.json')
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps({"source":"Camera reconstruction from approved 25 s L3 preview dab795e1a7e76e51f9d550abeaaaf6809ba2d7624d7a973b46f9f9ad42f08e6c; exact anchors at f0/f432, not archived original trajectory","poses":{i:p for i,p in enumerate(rows.tolist())}},separators=(',',':'))+'\n')
load(out)
