"""Measure entire processes, including reading the sequence and writing files."""
import sys,json,subprocess,time,statistics
from pathlib import Path
import numpy as np
import cv2

def timed(command):
    t=time.perf_counter()
    subprocess.run(command,check=True)
    return time.perf_counter()-t

def run(name,hd=False):
    output='output/'+('hd-' if hd else 'throughput-')+name
    args=['node','engines/kerr/cli/render.js'] if name=='cpu' else [sys.executable,'engines/kerr/backends/opencl/gpu-render.py']
    args+=['output/inclined.json',output]
    args+=['engines/kerr/examples/gpu-hd.json','48'] if hd else ['engines/kerr/examples/cinema.json','36','59']
    if name!='cpu':args+=['--precision',name]
    return timed(args)

def check(name):
    def pfm(backend):
        path=Path('output/hd-'+backend+'/0048.pfm')
        with path.open('rb') as f:
            if f.readline()!=b'PF\n' or f.readline()!=b'1920 1080\n' or float(f.readline())>=0:
                raise ValueError(path)
            return np.fromfile(f,'<f4').reshape(1080,1920,3)[::-1]
    delta=np.abs(pfm(name)-pfm('cpu'))
    if not np.isfinite(delta).all():raise ValueError(name)
    def png(tag,i):
        return cv2.imread(f'output/throughput-{tag}/{i:04}.png')
    errors=np.stack([cv2.absdiff(png(name,i),png('cpu',i)) for i in range(36,60)])
    return dict(hdMax=float(delta.max()),hdRMSE=float(np.sqrt(np.mean(delta**2))),
                clipPNGMax=int(errors.max()),clipPNGMean=float(errors.mean()))

if __name__=='__main__':
    stats={}
    for name in ['cpu','fp32','fp64']:
        if name!='cpu':run(name)
        clip=[run(name) for i in range(3)]
        stats[name]=dict(clipSec=clip,medianSec=statistics.median(clip),hdSec=run(name,True))
        if name!='cpu':stats[name].update(check(name))
    Path('output/gpu-test').mkdir(parents=True,exist_ok=True)
    Path('output/gpu-test/batch.json').write_text(json.dumps(stats,indent=2))
    print(stats)
