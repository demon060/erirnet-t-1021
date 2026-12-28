"""噪声标定:每个增益档位拟合 var = a*mean + b。

输入目录结构(每个 .npy 为 [N,H,W] 的连拍序列,已 BLC 并归一化到 [0,1],同一颜色平面,如 R):
  calib/gain_2.0/level_0.npy ... level_9.npy
  calib/gain_4.0/...
用法: python scripts/raw/calib_noise.py calib/ datasets/noise_table.json
输出 JSON: {"gains":[{"gain":2.0,"a":..,"b":..,"r2":..}, ...]}  (训练与部署共用)
"""
import sys, os, glob, json
import numpy as np


def fit_ab(levels, roi=64):
    m, v = [], []
    for fr in levels:
        _, H, W = fr.shape
        r = fr[:, H // 2 - roi // 2:H // 2 + roi // 2, W // 2 - roi // 2:W // 2 + roi // 2]
        m.append(r.mean())
        v.append(r.var(axis=0, ddof=1).mean())      # 时域方差:排除固定图案/阴影
    m, v = np.array(m), np.array(v)
    a, b = np.polyfit(m, v, 1)
    pred = a * m + b
    r2 = 1 - ((v - pred) ** 2).sum() / max(((v - v.mean()) ** 2).sum(), 1e-30)
    return float(a), float(max(b, 1e-9)), float(r2), m, v


if __name__ == '__main__':
    src, dst = sys.argv[1], sys.argv[2]
    out = []
    for gd in sorted(glob.glob(os.path.join(src, 'gain_*')), key=lambda p: float(p.split('gain_')[1])):
        levels = [np.load(f).astype(np.float64) for f in sorted(glob.glob(os.path.join(gd, 'level_*.npy')))]
        a, b, r2, m, v = fit_ab(levels)
        gain = float(gd.split('gain_')[1])
        print(f'gain {gain:g}: a={a:.3e} b={b:.3e} R2={r2:.4f}', '' if r2 > 0.98 else '  <-- R2<0.98,检查线性/预处理')
        out.append({'gain': gain, 'a': a, 'b': b, 'r2': r2})
    os.makedirs(os.path.dirname(dst) or '.', exist_ok=True)
    json.dump({'gains': out}, open(dst, 'w'), indent=1)
    print('saved', dst)
