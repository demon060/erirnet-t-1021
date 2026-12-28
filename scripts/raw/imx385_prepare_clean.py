#!/usr/bin/env python3
"""Prepare clean IMX385 GBRG RAW12 uint16 frames as packed RGGB training patches.

The resulting .npy files are uint16 [4,patch,patch], scaled to [0,65535].
Their channel order is canonical model order [R,G1,G2,B], matching ERIRNet-T.
Use only clean/long-exposure frames with no visible motion and no clipped highlights.
"""
import argparse
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "basicsr" / "utils"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from imx385_raw import read_raw12_u16, pack_gbrg, normalize_packed_gbrg, gbrg_to_rggb_channels

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True, help="directory containing clean .bin frames")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--alignment", choices=("lsb", "msb"), default="lsb")
    ap.add_argument("--black-level", type=float, nargs="+", default=[240.0],
                    help="sensor CFA order [G1,B,R,G2]")
    ap.add_argument("--white-level", type=float, default=4095.0)
    ap.add_argument("--patch", type=int, default=256, help="packed-domain patch size; 256=512x512 RAW")
    ap.add_argument("--stride", type=int, default=256)
    ap.add_argument("--max-sat-frac", type=float, default=0.001,
                    help="skip a frame if fraction of pixels >= white_level-8 exceeds this")
    args = ap.parse_args()
    src, dst = Path(args.input_dir), Path(args.output_dir)
    dst.mkdir(parents=True, exist_ok=True)
    files = sorted(src.glob("*.bin"))
    if not files:
        raise SystemExit(f"No .bin files in {src}")
    if args.patch <= 0 or args.stride <= 0:
        raise SystemExit("patch and stride must be positive")
    total = skipped = 0
    for path in files:
        raw = read_raw12_u16(path, args.width, args.height, args.alignment)
        sat_frac = float(np.mean(raw >= args.white_level - 8))
        if sat_frac > args.max_sat_frac:
            skipped += 1
            print(f"SKIP saturated {path.name}: fraction={sat_frac:.6f}")
            continue
        sensor = normalize_packed_gbrg(pack_gbrg(raw), args.black_level, args.white_level)
        model = gbrg_to_rggb_channels(sensor)
        model = np.clip(model, 0.0, 1.0)
        _, h, w = model.shape
        count = 0
        for y in range(0, h - args.patch + 1, args.stride):
            for x in range(0, w - args.patch + 1, args.stride):
                patch = np.rint(model[:, y:y+args.patch, x:x+args.patch] * 65535.0).astype(np.uint16)
                np.save(dst / f"{path.stem}_{y:04d}_{x:04d}.npy", patch)
                count += 1
        total += count
        print(f"{path.name}: saturation={sat_frac:.6g}, patches={count}")
    print(f"Done: {total} patches, {skipped} frames skipped")
    print("Saved patches use [R,G1,G2,B], uint16 [0,65535].")

if __name__ == "__main__":
    main()
