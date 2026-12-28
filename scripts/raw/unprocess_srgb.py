"""sRGB 图像 -> 线性 RGGB RAW("反处理"),思路来自 Brooks et al. 2019《Unprocessing Images for Learned Raw Denoising》。
这是简化实现:色调曲线、gamma、随机色彩矩阵、随机白平衡增益都按下面的写法,常数并非论文原值。
输出与 prep_raw.py 同格式:packed RGGB uint16 .npy([4,S,S],BLC=0,归一化到 [0,1])。

用法:
  python scripts/raw/unprocess_srgb.py --src DIV2K_train_HR --dst datasets/raw_patches/train --size 256 --per-image 4
  (--exposure-lo/hi:随机整体亮度缩放,<1 得到更暗的 RAW,覆盖更多低信号区间)
注意:源图经过相机 ISP,已被平滑;请与真实 RAW 干净图(FiveK/RAISE/SID 长曝光)混合使用。
"""
import os, glob, argparse
import numpy as np
import _common  # noqa
from raw_utils import pack_rggb


def inv_tone(x):
    """smoothstep(3x^2-2x^3)的逆。x∈[0,1]"""
    x = np.clip(x, 0.0, 1.0)
    return 0.5 - np.sin(np.arcsin(1.0 - 2.0 * x) / 3.0)


def fwd_tone(y):
    return 3 * y ** 2 - 2 * y ** 3


def inv_gamma(x):
    return np.maximum(x, 1e-8) ** 2.2


def random_ccm(rng, strength=0.12):
    """随机"相机色彩矩阵"(sRGB 线性 -> 相机 RGB):单位阵加扰动,每行归一化到和为 1(保证白点不偏)。"""
    m = np.eye(3) + strength * rng.standard_normal((3, 3))
    return m / m.sum(axis=1, keepdims=True)


def random_gains(rng):
    """白平衡增益(R, G, B):ISP 前向会乘这组增益,所以反处理要除掉。"""
    return np.array([rng.uniform(1.9, 2.4), 1.0, rng.uniform(1.5, 1.9)])


def mosaic_rggb(rgb):
    """[H,W,3] -> [H,W] RGGB"""
    H, W, _ = rgb.shape
    raw = np.empty((H, W), rgb.dtype)
    raw[0::2, 0::2] = rgb[0::2, 0::2, 0]
    raw[0::2, 1::2] = rgb[0::2, 1::2, 1]
    raw[1::2, 0::2] = rgb[1::2, 0::2, 1]
    raw[1::2, 1::2] = rgb[1::2, 1::2, 2]
    return raw


def unprocess(srgb, rng, exposure=1.0):
    """srgb: [H,W,3] float,值域 [0,1],H/W 为偶数。返回 (raw[H,W] ∈[0,1], meta)。"""
    lin = inv_gamma(inv_tone(srgb))                      # 逆色调 -> 逆 gamma
    ccm = random_ccm(rng)
    gains = random_gains(rng)
    cam = lin @ ccm.T                                    # sRGB 线性 -> 相机 RGB
    cam = np.maximum(cam, 0.0)
    raw_rgb = cam / gains * exposure                     # 逆白平衡 + 亮度缩放
    raw = mosaic_rggb(np.clip(raw_rgb, 0.0, 1.0).astype(np.float32))
    return raw, {'ccm': ccm, 'gains': gains, 'exposure': exposure}


def forward_flat(raw_rgb, meta):
    """测试用:对"平坦图像"逐通道取值后,按前向 ISP 还原回 sRGB(不含去马赛克)。"""
    cam = raw_rgb * meta['gains'] / meta['exposure']
    lin = np.linalg.solve(meta['ccm'], cam)
    return fwd_tone(np.maximum(lin, 0) ** (1 / 2.2))


def main():
    from PIL import Image
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True); ap.add_argument('--dst', required=True)
    ap.add_argument('--size', type=int, default=256, help='输出块边长(packed 像素)')
    ap.add_argument('--per-image', type=int, default=4)
    ap.add_argument('--exposure-lo', type=float, default=0.15); ap.add_argument('--exposure-hi', type=float, default=1.0)
    ap.add_argument('--seed', type=int, default=0)
    A = ap.parse_args()
    os.makedirs(A.dst, exist_ok=True)
    rng = np.random.default_rng(A.seed)
    files = sorted(f for f in glob.glob(os.path.join(A.src, '*')) if f.lower().endswith(('.png', '.jpg', '.jpeg')))
    n = 0
    for f in files:
        img = np.asarray(Image.open(f).convert('RGB'), np.float32) / 255.0
        S2 = A.size * 2
        if img.shape[0] < S2 or img.shape[1] < S2:
            continue
        stem = os.path.splitext(os.path.basename(f))[0]
        for j in range(A.per_image):
            y, x = rng.integers(0, (img.shape[0] - S2) // 2 + 1) * 2, rng.integers(0, (img.shape[1] - S2) // 2 + 1) * 2
            e = float(np.exp(rng.uniform(np.log(A.exposure_lo), np.log(A.exposure_hi))))   # 对数均匀
            raw, _ = unprocess(img[y:y + S2, x:x + S2], rng, e)      # 每个块独立的 CCM/增益/亮度
            np.save(f'{A.dst}/{stem}_u{j}.npy', (pack_rggb(raw) * 65535).round().astype(np.uint16))
            n += 1
    print('patches:', n)


if __name__ == '__main__':
    main()
