"""GPU replay of a grouped Pyro configuration, retaining scalar fields for rendering."""
import argparse
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np

from .cli import source_data, interpolate
from .physics.opencl import MAC


def run(config, folder, n, device):
    params = json.loads(config.read_text(encoding='utf8'))['parameters']
    src = config.parent/params['source']
    fps,frames = params['fps'],params['frames']
    if params['cutoff']<frames/fps or params['advection']!='maccormack':
        raise ValueError('Requires full-duration MacCormack source')
    data = source_data(src,frames/fps)
    rate,jet = params['rate'],params['jet']
    bound = np.max(np.abs(np.diff(data[1],axis=0))/np.diff(data[0])[:,None,None])+abs(jet)
    gpu = MAC(n,device)
    folder.mkdir(parents=True,exist_ok=False)
    out = folder/'results'
    (out/'fields').mkdir(parents=True)
    meta = dict(status='running',device=gpu.name,backend='OpenCL FP32',parameters=dict(params,resolution=n),
                command=[*sys.argv,'--source',str(src.resolve())],stored=['fuel','heat','emission'])
    start = time.perf_counter()
    def status(state):
        meta.update(status=state,elapsed_s=time.perf_counter()-start)
        tmp = folder/'state.tmp'
        tmp.write_text(json.dumps(meta,indent=2),encoding='utf8')
        tmp.replace(folder/'run.json')
    status('running')
    t,vmax = 0.,0.
    try:
        with (out/'metrics.csv').open('w',newline='') as f:
            writer = csv.writer(f)
            writer.writerow('time,steps,supply,fuel,heat,emission,height,div_before,div_after,vmax'.split(','))
            for frame in range(frames):
                end = (frame+1)/fps
                steps = 0
                supply = pre = post = 0.
                while end-t>1.e-12:
                    dt = min(end-t,1/(fps*params['substeps']),params['cfl']*gpu.h/max(bound,vmax,.01))
                    if dt<=0 or steps>=1000:
                        raise RuntimeError('Invalid timestep')
                    source = interpolate(data,t+.5*dt,jet)
                    a,b,vmax = map(float,gpu.advance(source,dt,rate,params['confinement'],params['guidance']))
                    pre,post = max(pre,a),max(post,b)
                    supply += rate*dt*source[1].sum()
                    t += dt
                    steps += 1
                fuel,heat = gpu.read(0),gpu.read(1)
                emission = heat**1.45*(.32+fuel)
                if min(fuel.min(),heat.min())<0 or not np.isfinite(emission).all():
                    raise FloatingPointError(frame)
                total = emission.sum(dtype=float)
                height = gpu.h*np.dot(emission.sum((0,1),dtype=float),np.arange(n)+.5)/max(total,1.e-30)
                writer.writerow([end,steps,supply,fuel.sum(dtype=float)*gpu.h**3,heat.sum(dtype=float)*gpu.h**3,
                                 total*gpu.h**3,height,pre,post,vmax])
                f.flush()
                np.savez(out/'fields'/f'{frame:04}.npz',time=end,h=gpu.h,fuel=fuel,heat=heat,emission=emission)
                if frame%12==0:
                    print(frame,steps,post,vmax,round(time.perf_counter()-start,2),flush=True)
    except BaseException:
        status('failed')
        raise
    status('succeeded')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('config',type=Path)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--resolution',type=int,required=True)
    parser.add_argument('--device',required=True)
    args = parser.parse_args()
    run(args.config,args.folder,args.resolution,args.device)
