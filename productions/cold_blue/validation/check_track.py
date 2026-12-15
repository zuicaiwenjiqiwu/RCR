import numpy as np, json
from multiprocessing import get_context
from pathlib import Path
from productions.cold_blue.rendering.cold import shoot, skyfield
from productions.cold_blue.rendering.cold_hpc import load
p=load(Path('productions/cold_blue/configs/camera-poses.json'))
y,x=np.mgrid[:54,:96]
def check(i):
    a,r=shoot(96,54,x+.5,y+.5,p[i],sigma=.0026)
    return i,int(np.count_nonzero(r.status)),round(float((r.universe<0).mean()),5)

if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    skyfield()
    with get_context('spawn').Pool(args.jobs) as pool:
        rows=pool.map(check,range(600))
    assert all(i==j for j,(i,_,_) in enumerate(rows)) and sum(b for _,b,_ in rows)==0
    data=dict(frame_count=len(rows),source='Reconstructed trajectory from approved preview',resolution=[96,54],
              failed_rays=sum(b for _,b,_ in rows),rays=len(rows)*96*54,
              control_frames={i:rows[i][2] for i in (0,72,168,240,288,324,336,384,432,480,520,552,599)})
    (args.output/'track-qa.json').write_text(json.dumps(data,indent=2)+'\n')
    print(data)
