"""Independently audit a paired E37 export and build a diagnostic contact sheet."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

TIMES = (450, 800, 875, 895, 898, 910)
MODELS = ("v1", "wide")
STATUSES = (0, 1, 4, 5, 6)
PANELS = ("optical", "accretion_disk", "ray_status", "causal_uncertainty", "model_difference")


def audit_model(path):
    with (path/"render_validation.json").open(encoding="utf-8-sig") as f:
        validation = json.load(f)
    with Image.open(path/"optical.png") as im:
        width,height = im.size
        if width*9 != height*16:
            raise ValueError(f"{path}: require exact 16:9")
    arrays = {k:np.load(path/(k+".npy"), allow_pickle=False)
              for k in ("status", "frequency_shift", "disk_linear")}
    s,g,rgb = (arrays[k] for k in ("status", "frequency_shift", "disk_linear"))
    if s.shape != (height,width) or not np.issubdtype(s.dtype,np.integer):
        raise ValueError(f"{path}: invalid ray-status array")
    if not np.isin(s,STATUSES).all():
        raise ValueError(f"{path}: unsupported/relabelled ray termination")
    if g.shape != s.shape or rgb.shape != (*s.shape,3):
        raise ValueError(f"{path}: diagnostic layers misaligned")
    if np.any(np.isinf(g)) or np.any(np.isfinite(g)&(g<=0)) or np.any(~np.isfinite(rgb)|(rgb<0)):
        raise ValueError(f"{path}: unphysical diagnostic radiance or frequency ratio")
    for panel in PANELS:
        with Image.open(path/(panel+".png")) as im:
            if im.size != (width,height):
                raise ValueError(f"{path}: image layers misaligned")
            im.load()
    with Image.open(path/"causal_uncertainty.png") as im:
        mask = np.asarray(im.convert("L"))>=128
    if not np.array_equal(mask,s!=1):
        raise ValueError(f"{path}: causal uncertainty mask fails to mark all non-sphere rays")
    return s,g,rgb,validation


def paired(root, times=TIMES):
    pairs=[]
    for t in times:
        a,b=(audit_model(root/str(t)/m) for m in MODELS)
        if a[0].shape != b[0].shape:
            raise ValueError(f"{t}M: unmatched image size")
        s,h = a[0],b[0]
        common = (s==1)&(h==1)
        both_emit=np.isfinite(a[1])&np.isfinite(b[1])
        peak=float(max(a[2].max(),b[2].max()))
        # Red is the untinted bolometric relative contribution (see E37 disk transfer).
        # These are screen-space means, not absolute luminosities or sky solid-angle integrals.
        re=(float(np.mean(a[2][...,0])),float(np.mean(b[2][...,0])))
        rel_disk = np.linalg.norm(a[2]-b[2],axis=-1)/peak if peak>0 else np.zeros(s.shape)
        pairs.append(dict(time_M=t, size_hw=list(s.shape), v1_sphere=int((s==1).sum()),
                          wide_sphere=int((h==1).sum()), common_sphere=int(common.sum()),
                          finite_disk_shift_pairs=int(both_emit.sum()),
                          causal_unknown_either=int((~common).sum()),
                          status_disagreements=int((s!=h).sum()),
                          peak_linear_disk_radiance=peak,
                          mean_disk_red={"v1":re[0],"wide":re[1]},
                          mean_relative_disk_red_difference=(
                              (re[1]-re[0])/re[0] if re[0]>0 else None),
                          paired_disk_radiance_diff_rms=float(np.sqrt(np.mean(rel_disk**2))),
                          common_sphere_disk_radiance_diff_rms=(
                              float(np.sqrt(np.mean(rel_disk[common]**2))) if common.any() else None)))
    return pairs


def sheet(root, path, times):
    # Rescale only for display. Scientific arrays and figures are kept separately.
    width,height=280,158
    with_fonts=[]
    for n in ("DejaVuSans.ttf","Arial.ttf"):
        try:
            with_fonts=[ImageFont.truetype(n,24), ImageFont.truetype(n,15)]
            break
        except OSError:
            pass
    big,small=with_fonts or [ImageFont.load_default(),ImageFont.load_default()]
    pad, top, row = 20, 88, height+30
    im=Image.new("RGB",(3*width+4*pad,top+len(times)*row+10),(15,19,26))
    draw=ImageDraw.Draw(im)
    draw.text((pad,14),"RCR / Binary merger optical study",fill=(237,241,250),font=big)
    for i, label in enumerate(("V1  /  BASELINE","15M WINDOW  /  CANDIDATE","V1  /  CAUSAL UNCERTAINTY")):
        draw.text((pad+i*(width+pad),52),label,fill=(153,185,208),font=small)
    for j,t in enumerate(times):
        for i,(model,name) in enumerate((("v1","optical"),("wide","optical"),("v1","causal_uncertainty"))):
            x,y=pad+i*(width+pad),top+j*row
            with Image.open(root/str(t)/model/(name+".png")) as orig:
                method=Image.Resampling.NEAREST if i==2 else Image.Resampling.LANCZOS
                panel=orig.convert("RGB").resize((width,height),method)
                im.paste(panel,(x,y))
            draw.text((x,y+height+4),f"{t} M" if i==0 else "white = non-sphere / unresolved" if i==2 else "",
                      fill=(176,191,204),font=small)
    im.save(path,optimize=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("frames",type=Path)
    p.add_argument("report",type=Path)
    p.add_argument("--times",nargs="+",type=int,default=TIMES)
    opts=p.parse_args()
    if len(set(opts.times))!=len(opts.times) or not all(t in TIMES for t in opts.times):
        p.error("choose distinct E37 benchmark times")
    result=paired(opts.frames,opts.times)
    opts.report.mkdir(parents=True,exist_ok=True)
    (opts.report/"pairs.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    sheet(opts.frames,opts.report/"keyframes.png",opts.times)


if __name__ == "__main__":
    main()
