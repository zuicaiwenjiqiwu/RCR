"""Display the RCR layers with a light spatial cleanup of opaque foreground only."""
if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import argparse,json
from pathlib import Path
import cv2,numpy as np
from pipelines.hybrid.hybrid import display

def main():
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("config",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("first",type=int)
    p.add_argument("last",type=int)
    a=p.parse_args()
    if a.first>a.last: p.error("invalid frame range")
    s=json.loads(a.config.read_text(encoding='utf8'))
    a.output.mkdir(parents=True,exist_ok=True)
    for i in range(a.first,a.last+1):
        frame=a.source/f'{i:04}'; meta=json.loads((frame/'plates.json').read_text())
        combined=None
        for j,layer in enumerate(meta['planes']):
            bg=cv2.imread(str(frame/f'bg{j}.exr'),-1)
            fg=cv2.imread(str(frame/f'fg{j}.exr'),-1)
            if bg is None or fg is None or not np.isfinite(fg).all() or not np.isfinite(bg).all():
                raise ValueError(f'non-finite or missing EXR at {i}')
            color=np.ascontiguousarray(fg[:,:,:3])
            alpha=fg[:,:,3].clip(0,1)
            solid=cv2.erode((alpha>.995).astype(np.float32),np.ones((5,5),np.uint8))
            luma=color@np.array([.0722,.7152,.2126],np.float32)
            # Never filter glazing, silhouette coverage, the ray-traced sky or
            # bright indicator lights. No mixing between successive frames.
            gate=.92*solid*np.clip((.075-luma)/.045,0,1)
            filtered=cv2.bilateralFilter(color,5,.006,1.55)
            front=color+gate[:,:,None]*(filtered-color)
            x=(front+bg*(1-alpha[:,:,None]))*2**layer['ev']/len(meta['planes'])
            combined=x if combined is None else combined+x
        if not cv2.imwrite(str(a.output/f'{i:04}.png'),display(combined,2**s.get("exposureEV",0),s.get("bloom",0))):
            raise ValueError(f'could not save frame {i}')

if __name__=='__main__':main()
