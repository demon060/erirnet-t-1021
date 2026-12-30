#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""IMX385 temporal-noise calibration for 8-bit RAW stored as uint16 << 4.

Expected Bayer is GBRG (G B / R G). The first row is cropped so packed order
becomes R,G1,G2,B. Fits per-folder/per-channel var_DN2 = a_DN*signal_DN+b_DN2.
The JSON 'gains' table is compatible with basicsr/utils/erir_degrade.py noise='table'.
"""
from __future__ import annotations
import argparse, csv, json, math, re
from pathlib import Path
import numpy as np

LUX_RE = re.compile(r"(\d+(?:\.\d+)?)\s*lux", re.I)

def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True)
    p.add_argument("--output", default="./noise_calibration/imx385")
    p.add_argument("--metadata-csv", required=True,
                   help="CSV columns: folder,gain_code,shs,exposure_ms; folder is folder name or relative path")
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--black-level", type=float, default=15.0, help="8-bit DN; verify with dark frames")
    p.add_argument("--white-level", type=float, default=255.0)
    p.add_argument("--raw-format", choices=["u8x16", "u12lsb"], default="u8x16")
    p.add_argument("--min-frames", type=int, default=32)
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--bins", type=int, default=16)
    p.add_argument("--min-pixels-per-bin", type=int, default=100)
    p.add_argument("--min-fit-points", type=int, default=8)
    p.add_argument("--min-signal-dn", type=float, default=1.0)
    p.add_argument("--min-signal-span-dn", type=float, default=5.0)
    p.add_argument("--min-r2", type=float, default=0.80)
    p.add_argument("--max-saturation", type=float, default=0.01)
    p.add_argument("--extensions", default=".raw,.bin")
    return p.parse_args()

def load_metadata(path):
    out = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            key = row["folder"].strip().replace("\\", "/").strip("/")
            out[key] = {
                "gain_code": float(row["gain_code"]),
                "shs": int(float(row["shs"])),
                "exposure_ms": float(row["exposure_ms"]),
            }
    return out

def read_frame(path, args):
    a = np.fromfile(path, dtype="<u2")
    if a.size != args.width * args.height:
        raise ValueError(f"{path}: got {a.size} samples, expected {args.width*args.height}")
    a = a.reshape(args.height, args.width)
    if args.raw_format == "u8x16":
        if np.any(a & 0xF) or np.any(a >> 12):
            raise ValueError(f"{path}: data violates 8-bit-left-shift-4 format")
        a = a >> 4
    else:
        if np.any(a > 4095):
            raise ValueError(f"{path}: values exceed 12-bit range")
    return a.astype(np.float32)

def pack_gbrg(raw, black):
    # GBRG = G B / R G; crop first row => R G / G B.
    c = raw[1:, :]
    h, w = c.shape[0] // 2 * 2, c.shape[1] // 2 * 2
    c = np.maximum(c[:h, :w] - black, 0.0)
    return np.stack((c[0::2,0::2], c[0::2,1::2],
                     c[1::2,0::2], c[1::2,1::2]), axis=0)

def temporal_stats(files, args):
    mean = m2 = None
    n = sat = total = 0
    for path in files:
        raw = read_frame(path, args)
        sat += int(np.count_nonzero(raw >= args.white_level))
        total += raw.size
        x = pack_gbrg(raw, args.black_level)
        n += 1
        if mean is None:
            mean, m2 = x.astype(np.float64), np.zeros_like(x, dtype=np.float64)
        else:
            delta = x - mean
            mean += delta / n
            m2 += delta * (x - mean)
    if n < 2:
        raise ValueError("need at least two frames")
    return mean, m2 / (n - 1), sat / max(total, 1), n

def fit_channel(signal, variance, args):
    x, y = signal.ravel(), variance.ravel()
    ok = np.isfinite(x) & np.isfinite(y) & (x >= args.min_signal_dn)
    x, y = x[ok], y[ok]
    edges = np.quantile(x, np.linspace(0, 1, args.bins + 1))
    bx, by, counts = [], [], []
    for i in range(args.bins):
        m = (x >= edges[i]) & ((x <= edges[i+1]) if i == args.bins-1 else (x < edges[i+1]))
        if int(m.sum()) >= args.min_pixels_per_bin:
            bx.append(float(np.median(x[m])))
            by.append(float(np.median(y[m])))
            counts.append(int(m.sum()))
    bx, by = np.asarray(bx), np.asarray(by)
    if len(bx) < args.min_fit_points:
        raise ValueError(f"only {len(bx)} valid bins")
    if bx.max() - bx.min() < args.min_signal_span_dn:
        raise ValueError(f"signal span too small ({bx.max()-bx.min():.3f} DN)")
    a, b = np.polyfit(bx, by, 1)
    pred = a*bx+b
    ssr = float(np.sum((by-pred)**2))
    sst = float(np.sum((by-by.mean())**2))
    r2 = 1-ssr/sst if sst > 0 else float("-inf")
    if a <= 0 or b < 0:
        raise ValueError(f"nonphysical fit a={a:.6g}, b={b:.6g}")
    if r2 < args.min_r2:
        raise ValueError(f"R2={r2:.4f} < {args.min_r2}")
    return {"a_dn":float(a),"b_dn2":float(b),"r2":r2,"fit_bins":len(bx),
            "signal_min_dn":float(bx.min()),"signal_max_dn":float(bx.max()),
            "valid_pixels":int(x.size),"bin_signal_dn":bx.tolist(),
            "bin_variance_dn2":by.tolist(),"bin_pixels":counts}

def main():
    args = parse_args()
    root = Path(args.root).expanduser().resolve()
    out = Path(args.output).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not root.is_dir():
        raise SystemExit(f"root not found: {root}")
    if args.white_level <= args.black_level:
        raise SystemExit("white-level must exceed black-level")
    metadata = load_metadata(args.metadata_csv)
    exts = tuple("." + e.strip().lower().lstrip(".") for e in args.extensions.split(",") if e.strip())
    folders = sorted(d for d in [root, *root.rglob("*")] if d.is_dir() and
                     any(f.is_file() and f.suffix.lower() in exts for f in d.iterdir()))
    accepted, rejected, rows = [], [], []
    scale = args.white_level - args.black_level
    print(f"RAW={args.raw_format}, GBRG, black={args.black_level}, white={args.white_level}, folders={len(folders)}")
    for folder in folders:
        rel = folder.relative_to(root).as_posix() if folder != root else folder.name
        meta = metadata.get(rel) or metadata.get(folder.name)
        files = sorted(f for f in folder.iterdir() if f.is_file() and f.suffix.lower() in exts)
        if args.max_frames:
            files = files[:args.max_frames]
        try:
            if meta is None:
                raise ValueError("metadata missing: add folder,gain_code,shs,exposure_ms to CSV")
            if len(files) < args.min_frames:
                raise ValueError(f"found {len(files)} frames; need {args.min_frames}")
            mean, var, sat, n = temporal_stats(files, args)
            if sat > args.max_saturation:
                raise ValueError(f"saturation ratio {sat:.3%} exceeds {args.max_saturation:.3%}")
            fits = {}
            for ci, ch in enumerate(("R","G1","G2","B")):
                fits[ch] = fit_channel(mean[ci], var[ci], args)
                f = fits[ch]
                for sx, vy, count in zip(f["bin_signal_dn"], f["bin_variance_dn2"], f["bin_pixels"]):
                    rows.append({"folder":rel,"lux":(float(LUX_RE.search(folder.name).group(1)) if LUX_RE.search(folder.name) else ""),
                                 "channel":ch,"signal_dn":sx,"variance_dn2":vy,"pixels":count,
                                 "frames":n,"gain_code":meta["gain_code"],"shs":meta["shs"],
                                 "exposure_ms":meta["exposure_ms"]})
            # Convert DN-domain coefficients to normalized [0,1] coefficients.
            a = float(np.exp(np.mean([np.log(fits[c]["a_dn"]) for c in fits])) / scale)
            b = float(np.exp(np.mean([np.log(fits[c]["b_dn2"]) for c in fits])) / (scale*scale))
            luxm = LUX_RE.search(folder.name)
            profile = {"folder":rel,"lux":float(luxm.group(1)) if luxm else None,**meta,
                       "frames":n,"saturation_ratio":sat,"a":a,"b":b,
                       "channel_fits":fits,
                       "min_channel_r2":min(f["r2"] for f in fits.values())}
            accepted.append(profile)
            print(f"[ACCEPT] {rel}: gain_code={meta['gain_code']:g}, SHS={meta['shs']}, exp={meta['exposure_ms']:g}ms, a={a:.6g}, b={b:.6g}")
        except Exception as e:
            rejected.append({"folder":rel,"frames_found":len(files),"reason":str(e)})
            print(f"[REJECT] {rel}: {e}")
    # Do not collapse different gain/exposure settings into one noise sample; table sampler
    # can draw among accepted profiles, while metadata remains attached for audit.
    data = {"sensor":"Sony IMX385","raw_storage":"uint16 little-endian; 8-bit payload in bits[11:4]",
            "effective_raw_bits":8,"raw_format":args.raw_format,"bayer_pattern":"GBRG",
            "packed_channel_order":["R","G1","G2","B"],"black_level_dn":args.black_level,
            "white_level_dn":args.white_level,"width":args.width,"height":args.height,
            "variance_model":"var = a * signal + b",
            "coefficient_domain":"normalized signal [0,1] and normalized variance",
            "fit_domain":"8-bit black-subtracted DN and DN^2",
            "normalization_scale_dn":scale,
            "exposure_formula":"Texp = Tframe - (SHS1 + 1) * TH",
            "exposure_calibration":{"SHS1_1_ms":39.9,"SHS1_1050_ms":2.6,
                                    "derived_TH_us":(39.9-2.6)/1049,
                                    "derived_Tframe_ms":39.9+2*((39.9-2.6)/1049)},
            "gains":[{"a":p["a"],"b":p["b"],"source":"IMX385","folder":p["folder"],
                      "lux":p["lux"],"gain_code":p["gain_code"],"shs":p["shs"],
                      "exposure_ms":p["exposure_ms"]} for p in accepted],
            "accepted_profiles":accepted,"rejected_profiles":rejected}
    (out/"noise_measurements.csv").write_text("",encoding="utf-8")
    with (out/"noise_measurements.csv").open("w",newline="",encoding="utf-8") as f:
        fields=["folder","lux","channel","signal_dn","variance_dn2","pixels","frames","gain_code","shs","exposure_ms"]
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    (out/"imx385_noise_model.json").write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(f"Done: accepted={len(accepted)}, rejected={len(rejected)}")
    print(f"CSV: {out/'noise_measurements.csv'}")
    print(f"JSON: {out/'imx385_noise_model.json'}")
    if not accepted: raise SystemExit("No valid profile; see rejected_profiles.")

if __name__ == "__main__":
    main()
