"""Run from project root. Compare lossless frames before encoding preview MP4s."""
import subprocess,sys,time,cv2,numpy as np,json
from pathlib import Path

def timed(cmd):
    start=time.perf_counter()
    subprocess.run(cmd,check=True)
    return time.perf_counter()-start

args=['engines/kerr/examples/cinema.json','0','143']
reference=Path('output/full-cpu')
result={'cpu':timed(['node','engines/kerr/cli/render.js','output/inclined.json',str(reference),*args])}
for mode in ['fp32','fp64']:
    out=Path('output/full-'+mode)
    seconds=timed([sys.executable,'engines/kerr/backends/opencl/gpu-render.py','output/inclined.json',str(out),*args,'--precision',mode])
    video=cv2.VideoWriter(str(out/'inclined.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),24,(480,270))
    if not video.isOpened(): raise RuntimeError("no mp4v encoder")
    errors=[]
    for i in range(144):
        name=f'{i:04}.png'
        frame=cv2.imread(str(out/name))
        video.write(frame)
        diff=cv2.absdiff(frame,cv2.imread(str(reference/name)))
        errors.append([float(diff.mean()),int(diff.max()),int((diff.max(axis=2)>5).sum())])
    video.release()
    cap=cv2.VideoCapture(str(out/'inclined.mp4'))
    if sum(1 for i in range(145) if cap.read()[0])!=144: raise RuntimeError("preview length")
    cap.release()
    data=json.loads((out/'gpu-0-143.json').read_text())
    result[mode]=dict(seconds=seconds,mae=float(np.mean(errors,axis=0)[0]),max=int(np.max(errors,axis=0)[1]),
                      over5=int(np.sum(errors,axis=0)[2]),samples=sum(s['samples'] for f in data['frames'].values() for s in f['planes']))
    Path('output/gpu-test').mkdir(parents=True,exist_ok=True)
    Path('output/gpu-test/full.json').write_text(json.dumps(result,indent=2))
print(result)
