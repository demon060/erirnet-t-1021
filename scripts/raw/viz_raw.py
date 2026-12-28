"""RAW 可视化(对应报告图 21 的做法:双线性去马赛克 + gamma + 色调映射),只需 numpy + PIL。
用法: python scripts/raw/viz_raw.py out.png [--max-val=4095] frame1.npy [frame2.npy ...]   # npy 为 [H,W] 线性 RGGB 或 packed [4,h,w]
并排保存多张图,便于对比 输入 / 复原 / 干净 的效果,也可用来目检 Bayer 相位是否正确。"""
import sys
import numpy as np
import _common  # noqa
from raw_utils import unpack_rggb, to_chw


def _conv3(x, k):
    p = np.pad(x, 1, mode='reflect')
    return sum(k[i, j] * p[i:i + x.shape[0], j:j + x.shape[1]] for i in range(3) for j in range(3))


def bilinear_demosaic(raw):
    """RGGB -> [H,W,3] 双线性去马赛克(归一化卷积)。"""
    H, W = raw.shape
    r = np.zeros((H, W), bool); g = np.zeros((H, W), bool); b = np.zeros((H, W), bool)
    r[0::2, 0::2] = True; b[1::2, 1::2] = True; g[0::2, 1::2] = True; g[1::2, 0::2] = True
    kc = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], float)
    kg = np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]], float)
    out = np.empty((H, W, 3), np.float64)
    for ch, (m, k) in enumerate(((r, kc), (g, kg), (b, kc))):
        num, den = _conv3(raw * m, k), _conv3(m.astype(float), k)
        out[..., ch] = np.where(m, raw, num / np.maximum(den, 1e-12))
    return out


def tone(rgb, gain=1.0):
    """线性 -> 显示:增益、gamma 1/2.2、smoothstep 色调曲线。"""
    x = np.clip(rgb * gain, 0, 1) ** (1 / 2.2)
    return 3 * x ** 2 - 2 * x ** 3


def to_u8(raw, gain=1.0):
    return (np.clip(tone(bilinear_demosaic(raw), gain), 0, 1) * 255 + 0.5).astype(np.uint8)


def main():
    from PIL import Image
    out, files = sys.argv[1], sys.argv[2:]
    max_val = 1.0
    if files and files[0].startswith('--max-val='):          # 例如 --max-val=4095(rawir 的 uint16 数据)
        max_val = float(files[0].split('=')[1]); files = files[1:]
    tiles = []
    for f in files:
        a = np.load(f).astype(np.float64) / max_val
        tiles.append(to_u8(unpack_rggb(to_chw(a)) if a.ndim == 3 else a))
    Image.fromarray(np.concatenate(tiles, axis=1)).save(out)
    print('saved', out)


if __name__ == '__main__':
    main()
