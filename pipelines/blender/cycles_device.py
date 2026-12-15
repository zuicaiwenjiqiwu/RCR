"""Cycles device selection for Blender 4.5 background jobs."""
import os

import bpy


def configure_cycles(scene):
    backend = os.environ.get("RCR_DEVICE", "CPU").strip().upper()
    if backend == "CPU":
        scene.cycles.device = "CPU"
        print("[RCR] Cycles device=CPU", flush=True)
        return
    if backend not in ("CUDA", "OPTIX"):
        raise ValueError(f"Invalid RCR_DEVICE={backend!r}, expected CPU, CUDA or OPTIX")

    print(f"[RCR] Cycles requested={backend}", flush=True)
    prefs = bpy.context.preferences.addons["cycles"].preferences
    try:
        prefs.compute_device_type = backend
    except TypeError as exc:
        raise RuntimeError(f"Cycles backend {backend} unavailable in this Blender build") from exc
    # Query live devices for this backend only. The list may also include the CPU.
    devices = prefs.get_devices_for_type(backend)
    for device in devices:
        device.use = device.type == backend
    selected = [d.name for d in devices if d.type == backend and d.use]
    if not selected or not prefs.has_active_device():
        raise RuntimeError(
            f"No usable Cycles {backend} GPU. Check driver and CUDA_VISIBLE_DEVICES="
            f"{os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')!r}. CPU fallback disabled."
        )
    scene.cycles.device = "GPU"
    print(f"[RCR] Cycles device={backend} GPUs={selected}", flush=True)
