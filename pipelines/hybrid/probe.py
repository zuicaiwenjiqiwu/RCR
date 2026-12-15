"""Independent Cycles round trip: encode world direction as RGB and recover it."""
if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import subprocess,json,sys
from pathlib import Path
from pipelines.hybrid.hybrid import ROOT,TOOLS,cv2,np,image,write
out=ROOT/"output/probe"
out.mkdir(parents=True,exist_ok=True)
blender=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"runtime/blender-4.5.17-windows-x64/blender.exe"
code="""
import {panoramaDirection,pixelDirection,cameraPose} from './engines/kerr/src/index.js'
import {writeFileSync} from 'node:fs'
const camera={width:96,height:54,fovYDeg:57,orientation:[.15,.24,-.31,Math.sqrt(1-.15**2-.24**2-.31**2)]}
for (const [name,cam,fn] of [['env',{width:512,height:256},panoramaDirection],['ref',camera,pixelDirection]]) {
  const v=new Float32Array(cam.width*cam.height*3)
  for(let y=0;y<cam.height;y++)for(let x=0;x<cam.width;x++){
    const [r,t,p]=fn(cam,x,y)
    v.set([.5+.5*p,.5-.5*r,.5-.5*t],3*(cam.width*y+x))
  }
  writeFileSync('output/probe/'+name+'.rgb',Buffer.from(v.buffer))
}
console.log(JSON.stringify({...camera,...cameraPose(camera)}))
"""
pose=json.loads(subprocess.check_output(["node","--input-type=module","-e",code],cwd=ROOT))
write(out/"plates.json",{"planes":[pose]})
write(out/"probe.json",{"jobs":[{"folder":str(out)}],"settings":{"samples":32},"probe":True})
image(out/"env0.exr",np.fromfile(out/"env.rgb",np.float32).reshape(256,512,3)[:,:,::-1])
with (out/"log.txt").open("w") as log:
    subprocess.run([str(blender),"-b","--factory-startup","--python-exit-code","1","-P",str(ROOT/"pipelines/blender/cycles.py"),"--",str(out/"probe.json")],stdout=log,stderr=subprocess.STDOUT,check=True)
actual=cv2.imread(str(out/"fg0.exr"),-1)[:,:,2::-1]*2-1
expected=np.fromfile(out/"ref.rgb",np.float32).reshape(54,96,3)*2-1
angle=np.arctan2(np.linalg.norm(np.cross(actual,expected),axis=2),(actual*expected).sum(axis=2))
result={"rmsRad":float(np.sqrt((angle**2).mean())),"maxRad":float(angle.max())}
write(out/"alignment.json",result)
print(result)
if not (result["rmsRad"]<.004 and result["maxRad"]<.015):
    raise RuntimeError("Cycles orientation mismatch")
