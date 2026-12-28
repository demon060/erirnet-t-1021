#!/usr/bin/env python3
"""Run ERIRNet-T on IMX385 GBRG RAW12 uint16 .bin.

Existing ERIRNet-T weights in this repository use canonical packed RGGB
channels [R,G1,G2,B]. This entry point maps sensor [G1,B,R,G2] to that order,
then maps model output back to the sensor's GBRG layout.
"""
import argparse
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "basicsr" / "models" / "archs", ROOT / "basicsr" / "utils"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from ERIRNetT_arch import build_erirnet
from imx385_raw import (
    read_raw12_u16, pack_gbrg, unpack_gbrg, black_level_vector,
    normalize_packed_gbrg, gbrg_to_rggb_channels,
    rggb_to_gbrg_channels, save_preview_png,
)

def load_state(model, checkpoint):
    obj = torch.load(checkpoint, map_location="cpu")
    if isinstance(obj, dict):
        for key in ("params_ema", "params", "state_dict", "model"):
            if key in obj and isinstance(obj[key], dict):
                obj = obj[key]
                break
    if obj and all(k.startswith("module.") for k in obj):
        obj = {k[7:]: v for k, v in obj.items()}
    model.load_state_dict(obj, strict=True)

def run_tiled(model, packed, core=256, halo=64):
    """Tiling in packed coordinates; core and halo must be multiples of 8."""
    _, h, w = packed.shape
    if core <= 0 or (h <= core and w <= core):
        with torch.inference_mode():
            return model(torch.from_numpy(packed[None]).float()).cpu().numpy()[0]
    mult = int(model.pad_mult)
    if core % mult or halo % mult:
        raise ValueError(f"core and halo must be multiples of {mult}")
    ph, pw = (-h) % core, (-w) % core
    padded = np.pad(packed, ((0, 0), (halo, halo + ph), (halo, halo + pw)), mode="reflect")
    out = np.empty((4, h + ph, w + pw), dtype=np.float32)
    size = core + 2 * halo
    with torch.inference_mode():
        for y in range(0, h + ph, core):
            for x in range(0, w + pw, core):
                tile = padded[:, y:y + size, x:x + size]
                pred = model(torch.from_numpy(tile[None]).float()).cpu().numpy()[0]
                out[:, y:y + core, x:x + core] = pred[:, halo:halo + core, halo:halo + core]
    return out[:, :h, :w]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--output-prefix", required=True)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--alignment", choices=("lsb", "msb"), default="lsb")
    ap.add_argument("--black-level", type=float, nargs="+", default=[240.0],
                    help="one value or four values in [G1,B,R,G2] order")
    ap.add_argument("--white-level", type=float, default=4095.0)
    ap.add_argument("--preset", choices=("tiny", "small"), default="tiny")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--core", type=int, default=256, help="packed pixels; 0=whole frame")
    ap.add_argument("--halo", type=int, default=64, help="packed pixels; validate against whole-frame output")
    ap.add_argument("--check-tile", action="store_true")
    args = ap.parse_args()

    raw = read_raw12_u16(args.input, args.width, args.height, args.alignment)
    packed_sensor = pack_gbrg(raw)
    linear_sensor = normalize_packed_gbrg(packed_sensor, args.black_level, args.white_level)
    packed_model = gbrg_to_rggb_channels(linear_sensor)

    model = build_erirnet(args.preset).to(args.device)
    load_state(model, args.checkpoint)
    model.eval()
    pred_model = run_tiled(model, packed_model, args.core, args.halo)
    pred_sensor = rggb_to_gbrg_channels(pred_model)
    pred_linear = unpack_gbrg(pred_sensor)

    prefix = Path(args.output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    linear_path = prefix.parent / (prefix.name + ".denoised_linear.npy")
    np.save(linear_path, pred_linear.astype(np.float32))

    bl = black_level_vector(args.black_level).reshape(4, 1, 1)
    pred_codes = np.clip(np.rint(pred_sensor * (float(args.white_level) - bl) + bl),
                         0, float(args.white_level)).astype(np.uint16)
    pred_mosaic = unpack_gbrg(pred_codes)
    raw_path = prefix.parent / (prefix.name + ".denoised_raw16.bin")
    pred_mosaic.astype("<u2").tofile(raw_path)
    png_path = prefix.parent / (prefix.name + ".denoised.png")
    save_preview_png(pred_mosaic, png_path, args.black_level, args.white_level)

    print("Input RAW:", raw.shape, raw.dtype, "range:", int(raw.min()), int(raw.max()))
    print("Sensor packed [G1,B,R,G2]:", packed_sensor.shape)
    print("Model packed [R,G1,G2,B]:", packed_model.shape)
    print("Output linear:", pred_linear.shape, "range:",
          float(pred_linear.min()), float(pred_linear.max()))
    print("Saved:", linear_path)
    print("Saved:", raw_path)
    print("Saved:", png_path)
    if args.check_tile and args.core > 0:
        whole = run_tiled(model, packed_model, core=0, halo=0)
        delta = np.abs(whole - pred_model)
        print("tile-vs-whole max abs:", float(delta.max()))
        print("tile-vs-whole mean abs:", float(delta.mean()))

if __name__ == "__main__":
    main()
