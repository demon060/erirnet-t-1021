#!/usr/bin/env python3
"""Build real short/long exposure IMX385 training pairs.

CSV format: noisy_bin,clean_bin,exposure_ratio
exposure_ratio = clean exposure time / noisy exposure time.
Frames must be tripod/static, same sensor mode, same gain, same crop and pixel
registration. No optical flow or image registration is performed here.
Saved NPZ arrays are float32 [4,patch,patch] in model channel order [R,G1,G2,B].
"""
import argparse
import csv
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
    ap.add_argument("--root", default=".")
    ap.add_argument("--list", required=True, help="CSV: noisy_bin,clean_bin,exposure_ratio")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--alignment", choices=("lsb", "msb"), default="lsb")
    ap.add_argument("--black-level", type=float, nargs="+", default=[240.0])
    ap.add_argument("--white-level", type=float, default=4095.0)
    ap.add_argument("--patch", type=int, default=256)
    ap.add_argument("--per-pair", type=int, default=64)
    ap.add_argument("--max-sat-frac", type=float, default=0.001)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    rows = list(csv.DictReader(open(args.list, newline="")))
    required = {"noisy_bin", "clean_bin", "exposure_ratio"}
    if not rows or not required.issubset(rows[0]):
        raise SystemExit(f"CSV header must contain {sorted(required)}")
    saved = skipped = 0
    for row in rows:
        nf, cf = root / row["noisy_bin"], root / row["clean_bin"]
        ratio = float(row["exposure_ratio"])
        if ratio <= 0:
            raise ValueError(f"Invalid exposure ratio for {nf}")
        noisy_raw = read_raw12_u16(nf, args.width, args.height, args.alignment)
        clean_raw = read_raw12_u16(cf, args.width, args.height, args.alignment)
        if noisy_raw.shape != clean_raw.shape:
            raise ValueError(f"shape mismatch: {nf} vs {cf}")
        sat = float(np.mean(clean_raw >= args.white_level - 8))
        if sat > args.max_sat_frac:
            skipped += 1
            print(f"SKIP saturated GT {cf.name}: fraction={sat:.6f}")
            continue
        noisy = normalize_packed_gbrg(pack_gbrg(noisy_raw), args.black_level, args.white_level)
        clean = normalize_packed_gbrg(pack_gbrg(clean_raw), args.black_level, args.white_level)
        # Scale the short-exposure signal/noise into the long-exposure brightness domain.
        noisy = noisy * ratio
        noisy = gbrg_to_rggb_channels(noisy)
        clean = gbrg_to_rggb_channels(clean)
        _, h, w = clean.shape
        if h < args.patch or w < args.patch:
            raise ValueError("patch larger than packed frame")
        stem = Path(row["noisy_bin"]).stem
        n = 0
        for j in range(args.per_pair):
            y = int(rng.integers(0, h - args.patch + 1))
            x = int(rng.integers(0, w - args.patch + 1))
            np.savez_compressed(
                out / f"{stem}_{j:04d}.npz",
                noisy=noisy[:, y:y+args.patch, x:x+args.patch].astype(np.float32),
                clean=clean[:, y:y+args.patch, x:x+args.patch].astype(np.float32),
                ratio=np.float32(ratio),
            )
            n += 1
        saved += n
        print(f"{nf.name} -> {cf.name}: ratio={ratio:g}, patches={n}")
    print(f"Done: {saved} paired patches, {skipped} saturated pairs skipped")
    print("IMPORTANT: inspect pair alignment and moving objects before training.")

if __name__ == "__main__":
    main()
