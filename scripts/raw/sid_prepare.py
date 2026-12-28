"""SID(Sony 子集,RGGB)数据准备。两种用法:

 clean : 只取长曝光图作"干净 GT 源"(推荐,用于合成噪声训练)
   python scripts/raw/sid_prepare.py clean --root /data/SID/Sony --list Sony_train_list.txt --out datasets/raw_patches/train
 pairs : 短曝光(噪声)-长曝光(干净)真实对,用于微调/验证(只对 Sony 传感器有代表性)
   python scripts/raw/sid_prepare.py pairs --root /data/SID/Sony --list Sony_val_list.txt --out datasets/sid_pairs/val --max-sigma 0.1

list 文件每行形如:  ./short/00001_00_0.1s.ARW ./long/00001_00_10s.ARW ISO200 F9
(以你下载到的 list 实际格式为准;解析只依赖前两个字段为路径。)
"""
import os, sys, argparse
import numpy as np
import _common  # noqa
from raw_utils import GAT


def parse_list(path):
    out = []
    for ln in open(path):
        t = ln.split()
        if len(t) >= 2:
            out.append((t[0], t[1], t[2] if len(t) > 2 else ''))
    return out


def fit_scale(xs, xl, blk=8, lo=0.03, hi=0.8):
    """整图亮度比 s:xs ≈ s * xl。块平均降噪后做最小二乘;不直接信任文件名里的曝光比。
    xs/xl: [H,W] 线性域(已 BLC 归一化)。返回 (s, 相关系数)。"""
    H, W = (xl.shape[0] // blk) * blk, (xl.shape[1] // blk) * blk
    f = lambda x: x[:H, :W].reshape(H // blk, blk, W // blk, blk).mean((1, 3))
    bs, bl = f(xs).ravel(), f(xl).ravel()
    m = (bl > lo) & (bl < hi)
    if m.sum() < 100:
        return None, 0.0
    s = float((bs[m] * bl[m]).sum() / (bl[m] ** 2).sum())
    corr = float(np.corrcoef(bs[m], bl[m])[0, 1])
    return s, corr


def estimate_ab(noisy_amp, clean, nbins=12, hi=0.9, min_px=2000):
    """放大域(noisy_amp = xs/s,与 clean 同亮度)里估计 var = a*x + b。
    用残差的 MAD 稳健方差,抑制错位/运动造成的离群值。noisy_amp/clean: [N] 展平的像素。"""
    e = noisy_amp - clean
    edges = np.quantile(clean[clean < hi], np.linspace(0, 1, nbins + 1))
    m_, v_, w_ = [], [], []
    for i in range(nbins):
        k = (clean >= edges[i]) & (clean < edges[i + 1])
        if k.sum() < min_px:
            continue
        r = e[k]
        sig = 1.4826 * np.median(np.abs(r - np.median(r)))
        m_.append(clean[k].mean()); v_.append(sig ** 2); w_.append(k.sum())
    if len(m_) < 4:
        return None
    m_, v_, w_ = map(np.array, (m_, v_, w_))
    A = np.stack([m_, np.ones_like(m_)], 1) * np.sqrt(w_)[:, None]
    a, b = np.linalg.lstsq(A, v_ * np.sqrt(w_), rcond=None)[0]
    pred = a * m_ + b
    r2 = 1 - ((v_ - pred) ** 2).sum() / max(((v_ - v_.mean()) ** 2).sum(), 1e-30)
    if a <= 0 or b <= 0:
        return None
    return float(a), float(b), float(r2)


def run_clean(A):
    from prep_raw import load_dng, save_patches
    os.makedirs(A.out, exist_ok=True)
    longs = sorted({p for _, p, _ in parse_list(A.list)})
    tot = 0
    for p in longs:
        f = os.path.join(A.root, p.lstrip('./'))
        stem = os.path.splitext(os.path.basename(f))[0]
        tot += save_patches(load_dng(f), A.out, stem, A.size, A.size)
    print('长曝光图', len(longs), '张 -> patches', tot)


def run_pairs(A):
    from prep_raw import load_dng
    from raw_utils import pack_rggb
    os.makedirs(A.out, exist_ok=True)
    rng = np.random.default_rng(0)
    kept = skipped = 0
    for sp, lp, iso in parse_list(A.list):
        xs = load_dng(os.path.join(A.root, sp.lstrip('./')))
        xl = load_dng(os.path.join(A.root, lp.lstrip('./')))
        n = min(xs.shape[0], xl.shape[0]) // 2 * 2, min(xs.shape[1], xl.shape[1]) // 2 * 2
        xs, xl = xs[:n[0], :n[1]], xl[:n[0], :n[1]]
        s, corr = fit_scale(xs, xl)
        if s is None or s <= 0 or corr < A.min_corr:
            skipped += 1; print('skip(对齐/亮度)', sp, s, corr); continue
        ps, pl = pack_rggb(xs / s), pack_rggb(xl)               # 放大域:噪声图与干净图同亮度
        idx = rng.choice(pl[0].size, 400000, replace=False)
        est = estimate_ab(ps[0].ravel()[idx], pl[0].ravel()[idx])  # 取 R 平面估计
        if est is None:
            skipped += 1; print('skip(噪声拟合失败)', sp); continue
        a, b, r2 = est
        sigma = GAT(a, b).sigma
        if sigma > A.max_sigma or r2 < A.min_r2:
            skipped += 1; print(f'skip(sigma={sigma:.3f} r2={r2:.2f})', sp); continue
        _, h, w = pl.shape
        stem = os.path.splitext(os.path.basename(sp))[0]
        for j in range(A.per_image):
            y, x = rng.integers(h - A.size + 1), rng.integers(w - A.size + 1)
            np.savez(f'{A.out}/{stem}_{j}.npz', noisy=ps[:, y:y + A.size, x:x + A.size].astype(np.float32),
                     clean=pl[:, y:y + A.size, x:x + A.size].astype(np.float32), ab=np.array([a, b]), s=s, iso=iso)
        kept += 1
    print(f'保留 {kept} 对,跳过 {skipped} 对')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['clean', 'pairs'])
    ap.add_argument('--root', required=True); ap.add_argument('--list', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--size', type=int, default=256)
    ap.add_argument('--per-image', type=int, default=8)
    ap.add_argument('--max-sigma', type=float, default=0.1, help='GAT 域噪声 σ 上限,超出 int8 输入网格的覆盖范围')
    ap.add_argument('--min-corr', type=float, default=0.9); ap.add_argument('--min-r2', type=float, default=0.8)
    A = ap.parse_args()
    run_clean(A) if A.mode == 'clean' else run_pairs(A)
