"""Screen-space AR, driven only by navigation values; independent from the sky render."""
import argparse
from functools import lru_cache
import json
import math
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def ease(x):
    t = max(0., min(1., x))
    return t*t*(3-2*t)


@lru_cache(maxsize=48)
def font(size, kind="mono"):
    # Reuse the production CJK fonts, including Windows/Droid alternatives.
    if kind == "serif":
        candidates = [os.getenv("RCR_FONT_SERIF"), os.getenv("RCR_FONT_SANS"),
                      "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
                      "/usr/share/fonts/google-droid/DroidSansFallback.ttf",
                      "C:/Windows/Fonts/simsun.ttc"]
    else:
        candidates = [os.getenv("RCR_FONT_MONO"), "DejaVuSansMono.ttf",
                      "C:/Windows/Fonts/consola.ttf", os.getenv("RCR_FONT_SANS")]
    for path in filter(None, candidates):
        try:
            return ImageFont.truetype(path, size, index=int(os.getenv("RCR_FONT_INDEX","0"))
                                      if str(path).endswith(".ttc") else 0)
        except OSError:
            continue
    if kind == "serif":
        return None
    return ImageFont.load_default(size=size)


def _numeric(state, key):
    value = state.get(key)
    if value is None:
        return None
    if not math.isfinite(float(value)):
        raise ValueError(f"Nonfinite navigation field {key}")
    return float(value)


def readouts(state):
    """Rows are optional; absent inputs must not turn into invented numbers."""
    r = _numeric(state, "radius")
    tau = _numeric(state, "proper_time_s")
    dt = _numeric(state, "time_to_horizon_s")
    tidal = _numeric(state, "tidal_gradient_s2")
    shift = _numeric(state, "frequency_shift")
    outside = state.get("horizon_status") == "outside"
    inside = state.get("horizon_status") == "inside"
    if (outside and dt is not None and dt < -1e-5) or (inside and dt is not None and dt > 1e-5):
        raise ValueError("Horizon model and time-to-crossing disagree")
    rows = {}
    if tau is not None:
        rows["proper"] = ("PROPER TIME", f"{tau:07.2f} s")
    if r is not None:
        rows["radius"] = ("RADIAL COORDINATE", f"{r:.4f} M")
    if inside:
        rows["status"] = ("NAV / HORIZON", "INTERIOR")
    elif outside:
        rows["status"] = (("TIME TO HORIZON", f"{max(dt,0):.2f} s") if dt is not None
                          else ("NAV / HORIZON", "EXTERIOR"))
    if tidal is not None:
        rows["tidal"] = ("TIDAL GRADIENT", f"{tidal:.2e} /s²")
    if shift is not None and shift > 0:
        rows["shift"] = ("FREQUENCY SHIFT", f"g {shift:.3f}")
    return rows


def render_hud(size, state):
    w, h = size
    t, duration = float(state["time_s"]), float(state.get("duration_s",45.))
    crossing = float(state.get("crossing_s",26.))
    rows = readouts(state)
    scale = max(1, min(4, math.ceil(960/w)))
    W, H = w*scale,h*scale
    canvas = Image.new("RGBA",(W,H))
    d = ImageDraw.Draw(canvas)
    k = W/960
    ice, body, amber = (146,203,226), (231,242,246), (255,186,101)
    alpha = ease((t+.05)/.75)*ease((duration-3.8-t)/.8)

    def text(x,y,msg,pt,col,opacity=1.,anchor="la"):
        if opacity <= 0:
            return
        d.text((round(W*x),round(H*y)),msg,font=font(max(4,round(pt*k))),anchor=anchor,
               fill=(*col,round(255*opacity)),stroke_width=max(1,round(k)),
               stroke_fill=(0,4,9,round(145*opacity)))

    def block(key,x,y,right=False):
        if key not in rows:
            return
        label, value = rows[key]
        anchor = "ra" if right else "la"
        color = amber if key=="status" and state.get("horizon_status")=="inside" else body
        text(x,y,label,13,ice,alpha*.94,anchor)
        text(x,y+.029,value,19,color,alpha,anchor)

    block("proper",.035,.033)
    block("status",.965,.033,True)
    block("radius",.035,.897)
    block("tidal",.965,.897,True)
    if "shift" in rows:
        text(.5,.93,"  ".join(rows["shift"]),14,ice,alpha*.90,"ma")
    # Short, non-overlapping messages. A predicted crossing is not a local measurement.
    for start,end,msg,color,active in (
        (.35,2.4,"PROPULSION OFF",ice,state.get("propulsion","off")=="off"),
        (2.5,5.8,"FREE FALL CONFIRMED",ice,state.get("free_fall",True)),
        (crossing,crossing+2.6,"EVENT HORIZON CROSSED",amber,state.get("horizon_status")=="inside"),
        (crossing+2.7,crossing+5.7,"ESCAPE TRAJECTORY: NONE",amber,state.get("horizon_status")=="inside")):
        if active and start <= t <= end:
            text(.5,.049,msg,15,color,alpha*ease((t-start)/.38)*ease((end-t)/.45),"ma")
    return canvas.resize(size,Image.Resampling.LANCZOS) if scale>1 else canvas


def credits(size,state):
    w,h = size
    remain = float(state.get("duration_s",45.))-float(state["time_s"])
    canvas = Image.new("RGBA",size)
    a = ease((3.8-remain)/.85)*ease((remain-.12)/.65)
    if a > 0:
        d = ImageDraw.Draw(canvas)
        typography = font(round(w*.035), "serif")
        if typography:
            msg = "事件视界不是时空的终点，而是归途的终点。"
        else:
            msg = "The horizon is not the end of spacetime, but of the way home."
            typography = font(max(4,round(w*.022)))
        d.text((w//2,h//2),msg,font=typography,anchor="mm",fill=(227,235,242,round(249*a)))
    return canvas


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--width",type=int,default=960)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    render_hud((args.width,round(args.width*9/16)),
               json.loads(args.state.read_text(encoding="utf8"))).save(args.output)
