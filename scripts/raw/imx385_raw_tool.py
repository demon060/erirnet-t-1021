#!/usr/bin/env python3
"""Convert IMX385 RAW12 uint16 GBRG .bin into packed linear NPY and PNG."""
import argparse
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from basicsr.utils.imx385_raw import read_raw12_u16, pack_gbrg, normalize_packed_gbrg, save_preview_png

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="RAW12 uint16 .bin")
    ap.add_argument("--output-prefix", required=True, help="output path prefix")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--alignment", choices=("lsb", "msb"), default="lsb")
    ap.add_argument("--black-level", type=float, nargs="+", default=[240.0],
                    help="one value or four values in [G1,B,R,G2] order")
    ap.add_argument("--white-level", type=float, default=4095.0)
    ap.add_argument("--save-training-u16", action="store_true",
                    help="also save BLC-normalized packed data quantized to uint16")
    args = ap.parse_args()
    prefix = Path(args.output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    raw = read_raw12_u16(args.input, args.width, args.height, args.alignment)
    packed = pack_gbrg(raw)
    linear = normalize_packed_gbrg(packed, args.black_level, args.white_level)
    npy_path = prefix.with_suffix(".packed_linear.npy")
    np.save(npy_path, linear)
    png_path = prefix.with_suffix(".preview.png")
    save_preview_png(raw, png_path, args.black_level, args.white_level)
    if args.save_training_u16:
        training_u16 = np.round(np.clip(linear, 0.0, 1.0) * 65535.0).astype(np.uint16)
        train_path = prefix.with_suffix(".packed_blc_u16.npy")
        np.save(train_path, training_u16)
        print("saved training-format:", train_path)
    print("RAW:", raw.shape, raw.dtype, "min/max:", int(raw.min()), int(raw.max()))
    print("Packed GBRG [G1,B,R,G2]:", packed.shape, packed.dtype)
    print("Linear packed:", linear.shape, linear.dtype, "min/max:", float(linear.min()), float(linear.max()))
    print("Saved:", npy_path)
    print("Saved:", png_path)

if __name__ == "__main__":
    main()
