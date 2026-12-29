#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""IMX385 temporal RAW noise calibration for ERIRNet-T-1021.

Reads 12-bit uint16 little-endian GBRG RAW frame sequences. Each capture folder
(one illumination level) is fitted independently to variance_DN2 = a_DN*signal_DN+b_DN2.
The output JSON contains the scalar "gains" entries expected by erir_degrade.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path

import numpy as np

LUX_RE = re.compile(r"(\d+(?:\.\d+)?)\s*lux", re.I)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, help="Root containing tp/visionary capture folders")
    p.add_argument("--output", default="./noise_calibration")
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--alignment", choices=("lsb", "msb"), default="lsb")
    p.add_argument("--black-level", type=float, default=240.0)
    p.add_argument("--white-level", type=float, default=4095.0)
    p.add_argument("--gain-db", type=float, default=30.0)
    p.add_argument("--exposure-register", default="0x41A")
    p.add_argument("--analog-gain-register", default="0x12C")
    p.add_argument("--frame-rate", type=float, default=25.0)
    p.add_argument("--min-frames", type=int, default=32)
    p.add_argument("--max-frames", type=int, default=0, help="0=all frames")
    p.add_argument("--bins", type=int, default=16)
    p.add_argument("--min-pixels-per-bin", type=int, default=100)
    p.add_argument("--min-fit-points", type=int, default=8)
    p.add_argument("--min-signal-dn", type=float, default=2.0)
    p.add_argument("--min-signal-span-dn", type=float, default=10.0)
    p.add_argument("--min-r2", type=float, default=0.95)
    p.add_argument("--max-saturation", type=float, default=0.01)
    p.add_argument("--saturation-dn", type=float, default=4090.0)
    p.add_argument("--extensions", default=".raw,.bin")
    return p.parse_args()


def discover_folders(root: Path, extensions):
    folders = []
    for d in [root, *root.rglob("*")]:
        if d.is_dir() and any(
            f.is_file() and f.suffix.lower() in extensions for f in d.iterdir()
        ):
            folders.append(d)
    return sorted(set(folders))


def get_meta(folder: Path, root: Path):
    rel = folder.relative_to(root).as_posix() if folder != root else folder.name
    low = rel.lower()
    source = "visionary" if "visionary" in low else (
        "tp" if re.search(r"(^|[/ _-])tp([/ _-]|$)", low) else "unknown"
    )
    m = LUX_RE.search(folder.name)
    return {"source": source, "folder": rel, "lux": float(m.group(1)) if m else None}


def read_frame(path: Path, args):
    a = np.fromfile(path, dtype="<u2")
    expected = args.width * args.height
    if a.size != expected:
        raise ValueError(f"{path}: {a.size} samples; expected {expected}. Check RAW dimensions/header.")
    a = a.reshape(args.height, args.width)
    if args.alignment == "lsb":
        a = a & 0x0FFF
    else:
        a = a >> 4
    return a.astype(np.float32)


def pack_gbrg_like_repo(raw, black):
    # Matches prep_raw.normalize_rggb(pattern='GBRG') then pack_rggb():
    # crop first row, crop to even dimensions, BLC, packed order R,G1,G2,B.
    c = raw[1:, :]
    h, w = (c.shape[0] // 2) * 2, (c.shape[1] // 2) * 2
    c = np.maximum(c[:h, :w] - black, 0.0)
    return np.stack((c[0::2, 0::2], c[0::2, 1::2],
                     c[1::2, 0::2], c[1::2, 1::2]), axis=0)


def temporal_mean_var(files, args):
    mean = m2 = None
    n = sat = total = 0
    for path in files:
        raw = read_frame(path, args)
        sat += int(np.count_nonzero(raw >= args.saturation_dn))
        total += raw.size
        x = pack_gbrg_like_repo(raw, args.black_level)
        n += 1
        if mean is None:
            mean = x.copy()
            m2 = np.zeros_like(x, dtype=np.float64)
        else:
            delta = x - mean
            mean += delta / n
            m2 += delta.astype(np.float64) * (x - mean).astype(np.float64)
    if n < 2:
        raise ValueError("Need at least two frames.")
    return mean.astype(np.float64), m2 / (n - 1), sat / max(total, 1), n


def fit_one_channel(signal, variance, args):
    x, y = signal.ravel(), variance.ravel()
    valid = np.isfinite(x) & np.isfinite(y) & (x >= args.min_signal_dn)
    x, y = x[valid], y[valid]
    if x.size < args.min_pixels_per_bin * args.min_fit_points:
        raise ValueError(f"not enough valid pixels ({x.size})")
    edges = np.quantile(x, np.linspace(0, 1, args.bins + 1))
    bx, by, counts = [], [], []
    for i in range(args.bins):
        mask = ((x >= edges[i]) & (x <= edges[i + 1])) if i == args.bins - 1 else (
            (x >= edges[i]) & (x < edges[i + 1])
        )
        count = int(mask.sum())
        if count >= args.min_pixels_per_bin:
            bx.append(float(np.median(x[mask])))
            by.append(float(np.median(y[mask])))
            counts.append(count)
    bx, by = np.asarray(bx), np.asarray(by)
    if len(bx) < args.min_fit_points:
        raise ValueError(f"only {len(bx)} valid bins")
    if bx.max() - bx.min() < args.min_signal_span_dn:
        raise ValueError("signal span too small")
    a, b = np.polyfit(bx, by, 1)
    pred = a * bx + b
    ss_res = float(np.sum((by - pred) ** 2))
    ss_tot = float(np.sum((by - by.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("-inf")
    return {
        "a_dn": float(a), "b_dn2": float(b), "r2": float(r2),
        "fit_bins": int(len(bx)), "signal_min_dn": float(bx.min()),
        "signal_max_dn": float(bx.max()), "valid_pixels": int(x.size),
        "bin_signal_dn": bx.tolist(), "bin_variance_dn2": by.tolist(),
        "bin_pixels": counts,
    }


def geo_mean(values):
    values = [float(v) for v in values if np.isfinite(v) and v > 0]
    if not values:
        raise ValueError("geometric mean requires positive coefficients")
    return math.exp(sum(math.log(v) for v in values) / len(values))


def main():
    args = parse_args()
    root = Path(args.root).expanduser().resolve()
    out = Path(args.output).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not root.is_dir():
        raise SystemExit(f"Input directory not found: {root}")
    if args.white_level <= args.black_level:
        raise SystemExit("--white-level must exceed --black-level")
    if args.bins < args.min_fit_points:
        raise SystemExit("--bins must be >= --min-fit-points")
    exts = tuple(e.strip().lower() if e.strip().startswith(".") else "." + e.strip().lower()
                 for e in args.extensions.split(",") if e.strip())
    folders = discover_folders(root, exts)
    if not folders:
        raise SystemExit(f"No RAW frames found under {root}")

    scale = args.white_level - args.black_level
    accepted, rejected, csv_rows = [], [], []
    print(f"Found {len(folders)} capture folder(s); fixed analog gain={args.gain_db:g} dB")
    print(f"RAW {args.width}x{args.height}, {args.alignment.upper()}, GBRG, "
          f"black={args.black_level:g}, white={args.white_level:g}")

    for folder in folders:
        meta = get_meta(folder, root)
        files = sorted(f for f in folder.iterdir() if f.is_file() and f.suffix.lower() in exts)
        if args.max_frames > 0:
            files = files[:args.max_frames]
        try:
            if len(files) < args.min_frames:
                raise ValueError(f"{len(files)} frames found; need {args.min_frames}")
            mean, var, sat_ratio, nframes = temporal_mean_var(files, args)
            if sat_ratio > args.max_saturation:
                raise ValueError(f"saturation {sat_ratio:.3%} exceeds {args.max_saturation:.3%}")
            fits = {}
            for ci, channel in enumerate(("R", "G1", "G2", "B")):
                f = fit_one_channel(mean[ci], var[ci], args)
                if f["r2"] < args.min_r2:
                    raise ValueError(f"{channel} R2={f['r2']:.4f} < {args.min_r2}")
                if f["a_dn"] <= 0 or f["b_dn2"] <= 0:
                    raise ValueError(f"{channel} has non-positive a/b")
                fits[channel] = f
                for sx, vy, npix in zip(f["bin_signal_dn"], f["bin_variance_dn2"], f["bin_pixels"]):
                    csv_rows.append({
                        **meta, "channel": channel, "signal": sx, "variance": vy,
                        "pixels": npix, "frames": nframes, "saturation_ratio": sat_ratio,
                    })
            a_dn = geo_mean([fits[c]["a_dn"] for c in ("R", "G1", "G2", "B")])
            b_dn2 = geo_mean([fits[c]["b_dn2"] for c in ("R", "G1", "G2", "B")])
            profile = {
                **meta, "gain_db": args.gain_db,
                "exposure_register": args.exposure_register,
                "analog_gain_register": args.analog_gain_register,
                "frame_rate": args.frame_rate, "frames": nframes,
                "saturation_ratio": sat_ratio, "a_dn": a_dn, "b_dn2": b_dn2,
                "a": a_dn / scale, "b": b_dn2 / (scale * scale),
                "min_channel_r2": min(fits[c]["r2"] for c in fits),
                "channel_fits": fits,
            }
            accepted.append(profile)
            print(f"[ACCEPT] {meta['folder']}: lux={meta['lux']} "
                  f"a={profile['a']:.7g} b={profile['b']:.7g} "
                  f"minR2={profile['min_channel_r2']:.4f}")
        except Exception as exc:
            rejected.append({**meta, "frames_found": len(files), "reason": str(exc)})
            print(f"[REJECT] {meta['folder']}: {exc}")

    accepted.sort(key=lambda p: (p["source"], p["lux"] if p["lux"] is not None else float("inf"),
                                 p["folder"]))
    data = {
        "sensor": "Sony IMX385", "raw_format": "12-bit uint16 little-endian",
        "bayer_pattern": "GBRG", "packed_channel_order": ["R", "G1", "G2", "B"],
        "gain_db": args.gain_db, "exposure_register": args.exposure_register,
        "analog_gain_register": args.analog_gain_register, "frame_rate": args.frame_rate,
        "width": args.width, "height": args.height,
        "black_level_dn": args.black_level, "white_level_dn": args.white_level,
        "normalization": "(RAW - black_level) / (white_level - black_level)",
        "normalization_scale_dn": scale, "variance_model": "var = a * signal + b",
        "coefficient_domain": "normalized [0,1] signal and variance",
        "fit_domain": "black-level-subtracted DN signal and DN^2 variance",
        "scalar_profile_reduction": "geometric_mean_of_four_packed_channels",
        "gains": [{"a": p["a"], "b": p["b"], "source": p["source"],
                   "folder": p["folder"], "lux": p["lux"],
                   "gain_db": p["gain_db"], "min_channel_r2": p["min_channel_r2"]}
                  for p in accepted],
        "accepted_profiles": accepted, "rejected_profiles": rejected,
        "fit_settings": {"min_frames": args.min_frames, "bins": args.bins,
                         "min_pixels_per_bin": args.min_pixels_per_bin,
                         "min_fit_points": args.min_fit_points, "min_r2": args.min_r2,
                         "max_saturation": args.max_saturation,
                         "saturation_dn": args.saturation_dn},
    }
    csv_path, json_path = out / "noise_measurements.csv", out / "imx385_noise_model.json"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        fields = ["source", "folder", "lux", "channel", "signal", "variance",
                  "pixels", "frames", "saturation_ratio"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(csv_rows)
    json_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Done: accepted={len(accepted)}, rejected={len(rejected)}")
    print(f"CSV: {csv_path}\nJSON: {json_path}")
    if not accepted:
        print("WARNING: no usable noise profiles; inspect rejected_profiles.")


if __name__ == "__main__":
    main()
