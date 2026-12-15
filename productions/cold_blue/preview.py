"""Small native render of the two reconstructed camera anchors."""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from engines.wormhole.optics import present
from .rendering.cold_hpc import load, stripe, ANCHORS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--poses", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--mode", choices=("preview", "full"), default="preview")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.mode == "full":
        if args.width != 1920 or args.workers < 1:
            parser.error("full mode requires width 1920 and positive workers")
        frames = args.output/"frames"
        subprocess.run([sys.executable, "-m", "productions.cold_blue.rendering.cold_hpc",
                        "--poses", args.poses, "--out", frames, "--workers", str(args.workers)], check=True)
        subprocess.run([sys.executable, "-m", "productions.cold_blue.composition.cold_encode",
                        frames, args.output/"Beyond-the-Throat-1080p.mp4"], check=True)
        return
    poses = load(args.poses)
    w = args.width
    if not 16 <= w <= 1920 or w % 16:
        parser.error("width must be a multiple of 16 in [16,1920]")
    h = w * 9 // 16
    args.output.mkdir(exist_ok=True, parents=True)
    for i in ANCHORS:
        hdr = np.empty((h, w, 3), dtype=np.float32)
        for y in range(0, h, 48):
            top, data, _, _ = stripe((y, poses[i], w, h))
            hdr[top:top+len(data)] = data
        Image.fromarray(present(hdr, glare=False)).save(args.output/f"{i:04}.png")


if __name__ == "__main__":
    main()
