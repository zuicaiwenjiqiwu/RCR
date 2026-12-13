"""Compose a physically solved foreground view, cockpit, coating and AR in independent passes."""
from pathlib import Path
from .cockpit import prepare_cabin, cabin_layers, DEFAULT
from .hud import render_hud, credits, ease
from .sound import audio
import cv2
import numpy as np
from PIL import Image


def _sdr(linear):
    x = np.maximum(linear,0)
    x = x/(1.+x)
    return np.rint(np.clip(np.where(x<.0031308,12.92*x,1.055*x**(1/2.4)-.055),
                           0.,1.)*255).astype("uint8")


def _exr(path, image):
    order = [2,1,0,3] if image.shape[2]==4 else [2,1,0]
    if not cv2.imwrite(str(path),image[:,:,order].astype(np.float32)):
        raise OSError(path)


def _veil(sky, alpha, strength):
    # Camera coating, not ray deflection: broad low-contrast light leakage near bright features.
    if not strength:
        return np.zeros_like(sky)
    h,w = sky.shape[:2]
    low = cv2.resize(np.minimum(sky,3), (max(w//12,5),max(h//12,5)), interpolation=cv2.INTER_AREA)
    spread = cv2.GaussianBlur(low,(0,0),1.7)
    return cv2.resize(spread,(w,h))*strength*(1.-alpha)


def composite(sky_rgb_linear_float32_hwc, state, *, hud=True, cabin=True, layers=None,
              panorama=None):
    """Return uint8 RGB. No calls to the solver; input linear RGB is never modified.

    Set cabin to the path returned by prepare_cabin, or False for the unobstructed view.
    Pass layers as a per-frame directory; callers own frame numbering and cache policy.
    """
    sky = np.asarray(sky_rgb_linear_float32_hwc,dtype=np.float32)
    if sky.ndim!=3 or sky.shape[2]!=3 or not np.isfinite(sky).all() or np.min(sky)<0:
        raise ValueError("Expected finite, nonnegative linear RGB")
    h,w = sky.shape[:2]
    size = (w,h)
    if cabin:
        folder = DEFAULT if cabin is True else cabin
        plate, illumination = cabin_layers(folder,state,sky,panorama)
    else:
        plate, illumination = np.zeros((h,w,4),np.float32), np.zeros_like(sky)
    alpha = plate[...,3:]
    grade = np.clip(float(state.get("blue_grade",.35)),0.,1.)
    tint = np.array([1-.41*grade,1-.07*grade,1+.40*grade],np.float32)
    exposure = 2**float(state.get("exposure_ev",.48))
    coating = _veil(sky,alpha,float(state.get("glass",.018)) if cabin else 0.)
    scene = sky*(1.-alpha) + coating + plate[...,:3]*.61 + illumination*.80
    # Glow is applied to scene radiance, never to a procedurally drawn shadow edge.
    soft = cv2.resize(np.clip(scene-.35,0.,5.),(max(4,w//4),max(4,h//4)),interpolation=cv2.INTER_AREA)
    bloom = cv2.resize(cv2.GaussianBlur(soft,(0,0),max(1.,w/240.)),size)
    display = _sdr((scene+float(state.get("bloom",.089))*bloom)*tint*exposure)
    fade = ease((float(state.get("duration_s",45.))-float(state["time_s"])-3.6)/1.5)
    if fade<1:
        display = np.rint(display*fade).astype("uint8")
    overlay = render_hud(size,state) if hud else Image.new('RGBA',size)
    text = credits(size,state) if hud else Image.new('RGBA',size)
    if layers is not None:
        out = Path(layers)
        out.mkdir(parents=True,exist_ok=True)
        _exr(out/"sky.exr",sky)
        _exr(out/"cabin.exr",plate)
        _exr(out/"lighting.exr",illumination)
        _exr(out/"glass.exr",coating)
        Image.fromarray(_sdr(coating)).save(out/"glass.png")
        Image.fromarray(display).save(out/"graded.png")
        overlay.save(out/"hud.png")
        text.save(out/"credits.png")
    frame = Image.fromarray(display)
    if hud:
        frame.paste(overlay,mask=overlay.getchannel("A"))
        frame.paste(text,mask=text.getchannel("A"))
    return np.asarray(frame)
