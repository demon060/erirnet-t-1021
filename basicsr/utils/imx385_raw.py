"""Sony IMX385 RAW12 (uint16 container) helpers for GBRG Bayer data.
Packed sensor channel order is [G1, B, R, G2]. Existing model checkpoints in this
repository were trained with canonical RGGB channel order [R, G1, G2, B].
"""
from pathlib import Path
import numpy as np

def read_raw12_u16(path, width=1920, height=1080, alignment="lsb"):
    path = Path(path)
    expected = int(width) * int(height) * 2
    actual = path.stat().st_size
    if actual != expected:
        raise ValueError(f"{path}: expected {expected} bytes for {width}x{height} uint16 RAW, got {actual}; check dimensions/stride")
    words = np.fromfile(path, dtype="<u2")
    if alignment == "lsb":
        raw = words & np.uint16(0x0FFF)
    elif alignment == "msb":
        raw = words >> np.uint16(4)
    else:
        raise ValueError("alignment must be 'lsb' or 'msb'")
    return raw.reshape(int(height), int(width)).astype(np.uint16, copy=False)

def pack_gbrg(raw):
    """[H,W] GBRG mosaic -> [4,H/2,W/2], channels [G1,B,R,G2]."""
    raw = np.asarray(raw)
    if raw.ndim != 2 or raw.shape[0] % 2 or raw.shape[1] % 2:
        raise ValueError("GBRG RAW must be 2-D with even height and width")
    return np.stack((raw[0::2, 0::2], raw[0::2, 1::2],
                     raw[1::2, 0::2], raw[1::2, 1::2]), axis=0)

def unpack_gbrg(packed):
    """[4,H/2,W/2] [G1,B,R,G2] -> [H,W] GBRG mosaic."""
    p = np.asarray(packed)
    if p.ndim != 3 or p.shape[0] != 4:
        raise ValueError("packed GBRG input must have shape [4,H/2,W/2]")
    _, h, w = p.shape
    raw = np.empty((2*h, 2*w), dtype=p.dtype)
    raw[0::2, 0::2], raw[0::2, 1::2] = p[0], p[1]
    raw[1::2, 0::2], raw[1::2, 1::2] = p[2], p[3]
    return raw

def gbrg_to_rggb_channels(p):
    """Reorder [G1,B,R,G2] to the repository's RGGB checkpoint order [R,G1,G2,B]."""
    p = np.asarray(p)
    if p.ndim != 3 or p.shape[0] != 4:
        raise ValueError("expected [4,H/2,W/2]")
    return np.ascontiguousarray(p[[2, 0, 3, 1]])

def rggb_to_gbrg_channels(p):
    """Reorder canonical [R,G1,G2,B] channels back to sensor [G1,B,R,G2]."""
    p = np.asarray(p)
    if p.ndim != 3 or p.shape[0] != 4:
        raise ValueError("expected [4,H/2,W/2]")
    return np.ascontiguousarray(p[[1, 3, 0, 2]])

def black_level_vector(black_level):
    b = np.asarray(black_level, dtype=np.float32).reshape(-1)
    if b.size == 1:
        b = np.repeat(b, 4)
    if b.size != 4:
        raise ValueError("black_level must be one value or four values [G1,B,R,G2]")
    return b

def normalize_packed_gbrg(packed_u16, black_level=240, white_level=4095):
    """BLC and normalize to linear float32; preserve negative values."""
    p = np.asarray(packed_u16, dtype=np.float32)
    if p.ndim != 3 or p.shape[0] != 4:
        raise ValueError("packed input must have shape [4,H/2,W/2]")
    bl = black_level_vector(black_level).reshape(4, 1, 1)
    span = float(white_level) - bl
    if np.any(span <= 0):
        raise ValueError("white_level must exceed every black level")
    return ((p - bl) / span).astype(np.float32)

def save_preview_png(raw_u16, output_path, black_level=240, white_level=4095, gamma=2.2):
    """Save a quick-look GBRG demosaic PNG; not a calibrated ISP output."""
    import cv2
    raw = np.asarray(raw_u16, dtype=np.float32)
    if raw.ndim != 2:
        raise ValueError("raw_u16 must be a 2-D mosaic")
    bl = float(np.mean(black_level_vector(black_level)))
    linear = np.clip((raw - bl) / (float(white_level) - bl), 0.0, 1.0)
    mosaic = np.round(linear * 65535.0).astype(np.uint16)
    bgr16 = cv2.cvtColor(mosaic, cv2.COLOR_BayerGB2BGR)
    bgr = np.clip(bgr16.astype(np.float32) / 65535.0, 0.0, 1.0)
    png = np.round(np.power(bgr, 1.0 / float(gamma)) * 255.0).astype(np.uint8)
    if not cv2.imwrite(str(output_path), png):
        raise IOError(f"failed to write PNG: {output_path}")
    return png
