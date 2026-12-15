"""Measure completed hybrid output and verify each MP4 frame against its PNG."""
if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import json,sys
from pathlib import Path
from pipelines.hybrid.hybrid import read,write,digest,cv2,np

root=Path(sys.argv[1])
first,last=map(int,sys.argv[2:4])
video=cv2.VideoCapture(str(root/f"clip-{first}-{last}.mp4"))
report=dict(frames=0,rays=0,retries=0,errors=0,peak=0,fps=video.get(cv2.CAP_PROP_FPS))
errors=[]
means=[]
key=None
for i in range(first,last+1):
    folder=root/f"{i:04}"
    done=read(folder/"done.json")
    if done["sha256"]!=digest([root/x for x in done["files"]]): raise ValueError(f"hash: {i}")
    if key is None: key=done["key"][:-len(str(i))]
    if done["key"]!=key+str(i): raise ValueError("mixed configurations")
    meta=read(folder/"plates.json")
    if meta["index"]!=i or abs(meta["fps"]-report["fps"])>.001: raise ValueError("timing")
    report["peak"]=max(report["peak"],done["max"])
    for j,p in enumerate(meta["planes"]):
        means.append(p["mean"])
        for name in ["skyStats","backgroundStats"]:
            s=p[name]
            report["rays"]+=s["samples"]
            report["retries"]+=s["retries"]
            report["errors"]+=s["error"]
        fg=cv2.imread(str(folder/f"fg{j}.exr"),-1)
        if not (np.isfinite(fg).all() and fg[:,:,3].min()<.01 and fg[:,:,3].max()>.99):
            raise ValueError(f"alpha: {i}")
    ok,v=video.read()
    png=cv2.imread(str(root/f"{i:04}.png"))
    if not ok or v.shape!=png.shape: raise ValueError(f"decode: {i}")
    errors.append(float(cv2.absdiff(v,png).mean()))
    report["frames"]+=1
if video.read()[0] or report["errors"] or max(errors)>12: raise ValueError("video or ray error")
report.update(width=v.shape[1],height=v.shape[0],videoMAE=float(np.mean(errors)),worstMAE=max(errors),
              skyMeanRange=np.ptp(means,axis=0).tolist())
write(root/"validation.json",report)
print(json.dumps(report,indent=2))
