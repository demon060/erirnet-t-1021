"""把 DNG(或你自己的 RAW)转成 packed RGGB uint16 小块 .npy([4,size,size],已 BLC、归一化、clip 到 [0,1])。
用法: python scripts/raw/prep_raw.py <src_dir(dng/arw/nef/cr2/raf)> <dst_dir> [size]
自有传感器的非 DNG RAW:自己读成 ndarray 后调用 normalize_rggb()/save_patches()。
划分训练/验证集请按"场景"分目录,不要按 patch 划分。"""
import sys, os, glob
import numpy as np
import _common  # noqa
from raw_utils import pack_rggb


def normalize_rggb(raw, black, white, pattern='RGGB'):
    """raw: [H,W] 原始码值;black: 标量或 [2,2](按 pattern 位置);pattern: 'RGGB'/'GRBG'/'GBRG'/'BGGR'。
    返回 BLC+归一化、已裁剪到 R 在左上角的 [H',W'](保留负值)。"""
    raw = raw.astype(np.float32)
    H, W = raw.shape
    bl = np.broadcast_to(np.asarray(black, np.float32), (2, 2))
    blf = np.tile(bl, (H // 2 + 1, W // 2 + 1))[:H, :W]
    raw = (raw - blf) / (float(white) - blf)
    dy, dx = {'RGGB': (0, 0), 'GRBG': (0, 1), 'GBRG': (1, 0), 'BGGR': (1, 1)}[pattern]
    raw = raw[dy:, dx:]                       # 裁掉首行/列使 R 回到左上角
    H, W = raw.shape
    return raw[:H // 2 * 2, :W // 2 * 2]


def load_dng(path):
    import rawpy
    with rawpy.imread(path) as r:
        raw = r.raw_image_visible.astype(np.float32)
        pat = r.raw_pattern.copy()
        desc = r.color_desc.decode()
        bl = np.array(r.black_level_per_channel, np.float32)
        wl = float(r.white_level)
    colors = np.array([[desc[pat[i, j]] for j in range(2)] for i in range(2)])  # 'R','G','B'
    pattern = ''.join(colors.flatten())            # 如 'RGGB';color_desc 为 RGBG 时两个 G 都记作 'G'
    assert pattern in ('RGGB', 'GRBG', 'GBRG', 'BGGR'), f'非标准 Bayer: {pattern}'
    blm = np.array([[bl[pat[i, j]] for j in range(2)] for i in range(2)], np.float32)
    return normalize_rggb(raw, blm, wl, pattern)


def save_patches(raw, out_dir, stem, size=256, stride=256):
    p = np.clip(pack_rggb(raw), 0, 1)          # 干净 GT 可以裁到 0
    _, h, w = p.shape
    n = 0
    for y in range(0, h - size + 1, stride):
        for x in range(0, w - size + 1, stride):
            blk = (p[:, y:y + size, x:x + size] * 65535).round().astype(np.uint16)
            np.save(f'{out_dir}/{stem}_{y}_{x}.npy', blk)
            n += 1
    return n


if __name__ == '__main__':
    src, dst = sys.argv[1], sys.argv[2]
    size = int(sys.argv[3]) if len(sys.argv) > 3 else 256
    os.makedirs(dst, exist_ok=True)
    tot = 0
    files = sorted(f for f in glob.glob(f'{src}/*') if f.lower().endswith(('.dng', '.arw', '.nef', '.cr2', '.raf')))
    for f in files:
        tot += save_patches(load_dng(f), dst, os.path.splitext(os.path.basename(f))[0], size, size)
    print('patches:', tot)
