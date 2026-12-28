#!/usr/bin/env python3
"""对一张 RGB PNG(例如 1080P 低光图)做 AI 降噪,并与原图比较。

降噪用 NAFNet 官方的 SIDD 预训练模型(RGB 输入,真实手机噪声),通过官方 basicsr/demo.py 运行;
本脚本负责:调用官方 demo、做对比图(并排、放大裁剪、差异图)、给出无参考指标。

用法(在 NAFNet 仓库根目录;先准备好权重,见下):
  python denoise_compare_rgb.py --input low.png
  python denoise_compare_rgb.py --input low.png --opt options/test/SIDD/NAFNet-width32.yml   # 显存不够时用 width32(需对应权重)
  python denoise_compare_rgb.py --input low.png --denoised other_result.png                  # 不跑模型,只比较已有的降噪结果
  python denoise_compare_rgb.py --input low.png --dry-run                                    # 只打印将要执行的命令

权重:NAFNet 官方 README 的 Pretrained models 表里下载 NAFNet-SIDD-width64.pth(Google Drive / 百度网盘链接以官方为准),
放到 experiments/pretrained_models/ 下。依赖(demo.py 需要):pip install opencv-python scikit-image lmdb addict future tqdm yapf pyyaml scipy

重要限制:这个模型是 sRGB 域、在 SIDD 的手机真实噪声上训练的。它不是我们训练的 RAW 版 ERIRNet(那个吃 RGGB RAW,不能直接喂 RGB PNG)。
对你相机的 RGB 图,它可能降噪不足或过度平滑;没有干净参考图时,下面的指标只能做相对参考,最终以目视为准。
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile

import numpy as np


# ------------------------------------------------------------------ 图像读写
def read_rgb(path):
    """PNG -> float32 [H,W,3] RGB [0,1](支持 8/16 位、灰度、带 alpha;路径可含中文)。"""
    try:
        import cv2
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise IOError(f'无法解码: {path}')
        if img.ndim == 2:
            img = np.stack([img] * 3, -1)
        elif img.shape[2] == 4:
            img = img[:, :, :3]
        img = img[:, :, ::-1]
    except ImportError:
        from PIL import Image
        img = np.asarray(Image.open(path).convert('RGB'))
    scale = 65535.0 if img.dtype == np.uint16 else 255.0
    return np.ascontiguousarray(img.astype(np.float32) / scale)


def write_rgb(path, img):
    out = (np.clip(img, 0, 1) * 255.0 + 0.5).astype(np.uint8)
    try:
        import cv2
        ok, buf = cv2.imencode('.png', out[:, :, ::-1])
        if not ok:
            raise IOError('PNG 编码失败')
        buf.tofile(path)
    except ImportError:
        from PIL import Image
        Image.fromarray(out).save(path)


# ------------------------------------------------------------------ 指标(numpy)
def luma(img):
    return 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]


def immerkaer_sigma(gray01):
    """Immerkaer 快速噪声估计(输入 [0,1] 灰度),返回 8 位刻度下的噪声标准差 σ。对纹理丰富的图会偏高,只作相对比较。"""
    g = gray01.astype(np.float64) * 255.0
    c = (g[:-2, :-2] - 2 * g[:-2, 1:-1] + g[:-2, 2:] - 2 * g[1:-1, :-2] + 4 * g[1:-1, 1:-1]
         - 2 * g[1:-1, 2:] + g[2:, :-2] - 2 * g[2:, 1:-1] + g[2:, 2:])
    return float(np.sqrt(np.pi / 2) / 6.0 * np.abs(c).mean())


def _gauss_blur(x, sigma):
    try:
        from scipy.ndimage import gaussian_filter
        return gaussian_filter(x, sigma)
    except ImportError:
        import cv2
        return cv2.GaussianBlur(x, (0, 0), sigma)


def laplacian_var(gray01):
    g = gray01.astype(np.float64)
    lap = g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4 * g[1:-1, 1:-1]
    return float(lap.var())


def edge_strength_ratio(orig_gray, den_gray, top=0.05):
    """在"原图平滑后梯度最强的 top% 像素"处,比较降噪图与原图平滑后的梯度幅值之比(接近 1 表示强边缘保留得好)。"""
    so, sd = _gauss_blur(orig_gray.astype(np.float64), 1.5), _gauss_blur(den_gray.astype(np.float64), 1.5)

    def grad(a):
        gy, gx = np.gradient(a)
        return np.hypot(gx, gy)
    go, gd = grad(so), grad(sd)
    thr = np.quantile(go, 1 - top)
    m = go >= thr
    return float(gd[m].mean() / max(go[m].mean(), 1e-12))


def _ssim_gray(a, b, win=7):
    """简化 SSIM(均匀窗口),用于衡量"改动量",不是画质指标。"""
    a, b = a.astype(np.float64), b.astype(np.float64)
    k = np.ones(win) / win

    def f(x):
        x = np.apply_along_axis(lambda r: np.convolve(r, k, 'valid'), 1, x)
        return np.apply_along_axis(lambda c: np.convolve(c, k, 'valid'), 0, x)
    ma, mb = f(a), f(b)
    saa, sbb, sab = f(a * a) - ma * ma, f(b * b) - mb * mb, f(a * b) - ma * mb
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return float((((2 * ma * mb + c1) * (2 * sab + c2)) / ((ma ** 2 + mb ** 2 + c1) * (saa + sbb + c2))).mean())


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float('inf') if mse == 0 else 10 * np.log10(1.0 / mse)


def compute_metrics(orig, den):
    go, gd = luma(orig), luma(den)
    # SSIM 在降采样后算,避免 1080P 下逐行卷积太慢
    step = max(1, int(round(max(go.shape) / 640)))
    return {
        '平均亮度(原图)': float(go.mean()), '平均亮度(降噪)': float(gd.mean()),
        '噪声估计σ(原图,8bit刻度)': immerkaer_sigma(go), '噪声估计σ(降噪,8bit刻度)': immerkaer_sigma(gd),
        '拉普拉斯方差比(降噪/原图)': laplacian_var(gd) / max(laplacian_var(go), 1e-18),
        '强边缘梯度保留率': edge_strength_ratio(go, gd),
        '降噪图 vs 原图 PSNR(改动量)': psnr(orig, den),
        '降噪图 vs 原图 SSIM(改动量)': _ssim_gray(go[::step, ::step], gd[::step, ::step]),
    }


# ------------------------------------------------------------------ 可视化
def display_gain(img, target=0.35):
    """低光图直接看会几乎全黑:只用于显示,按平均亮度算出放大倍数(上限 32)。保存的降噪结果不受影响。"""
    m = float(luma(img).mean())
    return min(max(target / max(m, 1e-6), 1.0), 32.0)


def apply_display(img, gain):
    return np.clip(img * gain, 0, 1) ** (1 / 2.2) if gain > 1.0 else img


def pick_crops(orig, size=192, n=3):
    """选 n 个裁剪窗口:最暗平坦区(噪声最显眼)、最强边缘区、图像中心。返回左上角坐标列表。"""
    g = luma(orig)
    H, W = g.shape
    s = size
    ys, xs = np.arange(0, H - s + 1, s // 2), np.arange(0, W - s + 1, s // 2)
    best_flat, best_edge = None, None
    lo, ed = np.inf, -np.inf
    gy, gx = np.gradient(_gauss_blur(g.astype(np.float64), 1.5))
    gm = np.hypot(gx, gy)
    q40 = float(np.quantile(gm, 0.4))
    for y in ys:
        for x in xs:
            m, e = g[y:y + s, x:x + s].mean(), gm[y:y + s, x:x + s].mean()
            if e < q40 and m < lo and m > 0.002:      # 平坦且最暗(但不是纯黑)
                lo, best_flat = m, (y, x)
            if e > ed:
                ed, best_edge = e, (y, x)
    centre = ((H - s) // 2, (W - s) // 2)
    out = [c for c in (best_flat, best_edge, centre) if c is not None]
    return out[:n]


def up(img, k):
    return np.repeat(np.repeat(img, k, axis=0), k, axis=1)


def save_visuals(orig, den, out_dir, stem, size=192, zoom=3, diff_gain=8.0):
    gain = display_gain(orig)
    ov, dv = apply_display(orig, gain), apply_display(den, gain)           # 原图和降噪图用同一个显示增益
    write_rgb(os.path.join(out_dir, f'{stem}_compare.png'), np.concatenate([ov, dv], axis=1))
    diff = np.abs(orig - den)
    write_rgb(os.path.join(out_dir, f'{stem}_diff.png'), np.clip(diff * diff_gain * max(gain, 1.0), 0, 1))
    rows = []
    for (y, x) in pick_crops(orig, size):
        a_, b_ = ov[y:y + size, x:x + size], dv[y:y + size, x:x + size]
        rows.append(np.concatenate([up(a_, zoom), np.ones((size * zoom, 8, 3), np.float32), up(b_, zoom)], axis=1))
    if rows:
        sep = np.ones((8, rows[0].shape[1], 3), np.float32)
        stack = rows[0]
        for r in rows[1:]:
            stack = np.concatenate([stack, sep, r], axis=0)
        write_rgb(os.path.join(out_dir, f'{stem}_crops.png'), stack)
    return gain


# ------------------------------------------------------------------ 调用 NAFNet 官方 demo
def make_opt_with_weights(opt_path, weights, tmpdir):
    """复制 yml,把 path.pretrain_network_g 换成指定权重(只改文本,保留 yml 里的特殊标签)。"""
    text = open(opt_path, 'r', encoding='utf-8').read()
    new, n = re.subn(r'(pretrain_network_g\s*:\s*).*', lambda m: m.group(1) + weights.replace('\\', '/'), text)
    if n == 0:
        raise RuntimeError(f'{opt_path} 里没有 pretrain_network_g,无法替换权重')
    out = os.path.join(tmpdir, os.path.basename(opt_path))
    open(out, 'w', encoding='utf-8').write(new)
    return out


def build_command(root, opt, inp, out):
    return [sys.executable, os.path.join('basicsr', 'demo.py'), '-opt', opt, '--input_path', inp, '--output_path', out]


def read_pretrain_path(opt_path):
    m = re.search(r'pretrain_network_g\s*:\s*(\S+)', open(opt_path, 'r', encoding='utf-8').read())
    return m.group(1) if m else None


def run_nafnet(root, opt, weights, inp, out, dry_run=False):
    if not os.path.isfile(os.path.join(root, 'basicsr', 'demo.py')):
        raise FileNotFoundError(f'{root} 下没有 basicsr/demo.py:请在 NAFNet 仓库根目录运行,或用 --nafnet-root 指定')
    opt_path = opt if os.path.isabs(opt) else os.path.join(root, opt)
    if not os.path.isfile(opt_path):
        raise FileNotFoundError(f'找不到配置 {opt_path}')
    tmp = tempfile.mkdtemp(prefix='nafnet_opt_')
    if weights:
        if not os.path.isfile(weights):
            raise FileNotFoundError(f'找不到权重 {weights}')
        opt_path = make_opt_with_weights(opt_path, os.path.abspath(weights), tmp)
    else:
        rel = read_pretrain_path(opt_path)
        w = None if rel is None else (rel if os.path.isabs(rel) else os.path.join(root, rel))
        if w and not os.path.isfile(w):
            raise FileNotFoundError(
                f'找不到权重 {w}\n请从 NAFNet 官方 README 的 Pretrained models 表下载对应的 .pth(SIDD 去噪:NAFNet-SIDD-width64.pth),'
                f'放到 {os.path.dirname(w)}/;或用 --weights 指定路径。')
    cmd = build_command(root, opt_path, os.path.abspath(inp), os.path.abspath(out))
    print('将执行:', ' '.join(cmd), f'\n  (工作目录 {root},PYTHONPATH 指向仓库根目录)')
    if dry_run:
        return
    env = dict(os.environ, PYTHONPATH=root + os.pathsep + os.environ.get('PYTHONPATH', ''))
    r = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True)
    if r.returncode != 0 or not os.path.isfile(out):
        tail = '\n'.join((r.stdout + '\n' + r.stderr).strip().splitlines()[-25:])
        raise RuntimeError('NAFNet demo 运行失败,最后输出:\n' + tail +
                           '\n常见原因:缺依赖(opencv-python scikit-image lmdb addict future tqdm yapf)、'
                           '缺 basicsr/version.py(先在仓库根目录执行 python setup.py develop --no_cuda_ext)、显存不足(改用 width32)。')


def main():
    ap = argparse.ArgumentParser(description='RGB PNG 降噪并与原图比较')
    ap.add_argument('--input', required=True, help='输入的 RGB PNG')
    ap.add_argument('--nafnet-root', default=os.getcwd(), help='NAFNet 仓库根目录(默认当前目录)')
    ap.add_argument('--opt', default='options/test/SIDD/NAFNet-width64.yml')
    ap.add_argument('--weights', default=None, help='覆盖 yml 里的权重路径')
    ap.add_argument('--denoised', default=None, help='已有的降噪结果;给了就不再运行模型')
    ap.add_argument('--out-dir', default='denoise_out')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--crop', type=int, default=192)
    ap.add_argument('--zoom', type=int, default=3)
    A = ap.parse_args()

    os.makedirs(A.out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(A.input))[0]
    den_path = A.denoised or os.path.join(A.out_dir, f'{stem}_denoised.png')
    if not A.denoised:
        run_nafnet(os.path.abspath(A.nafnet_root), A.opt, A.weights, A.input, den_path, A.dry_run)
        if A.dry_run:
            return
    orig, den = read_rgb(A.input), read_rgb(den_path)
    if orig.shape != den.shape:
        raise ValueError(f'尺寸不一致: 原图 {orig.shape} vs 降噪图 {den.shape}')
    print(f'\n原图 {A.input}  {orig.shape[1]}x{orig.shape[0]}\n降噪图 {den_path}')
    m = compute_metrics(orig, den)
    print('\n指标(无参考,仅供相对比较):')
    for k, v in m.items():
        print(f'  {k:<30s} {v:10.4f}')
    s0, s1 = m['噪声估计σ(原图,8bit刻度)'], m['噪声估计σ(降噪,8bit刻度)']
    print(f'\n噪声估计下降 {100 * (1 - s1 / s0):.1f}%;亮度变化 {m["平均亮度(降噪)"] - m["平均亮度(原图)"]:+.4f}'
          f'(应接近 0);强边缘梯度保留 {100 * m["强边缘梯度保留率"]:.0f}%(越接近 100% 细节保留越好)')
    gain = save_visuals(orig, den, A.out_dir, stem, A.crop, A.zoom)
    print(f'\n已保存到 {A.out_dir}/:{stem}_compare.png(左原图右降噪)、{stem}_crops.png(放大裁剪)、{stem}_diff.png(差异)'
          + (f'\n(原图较暗,对比图已按 x{gain:.1f} 提亮并加 gamma,仅用于显示;{stem}_denoised.png 未做提亮)' if gain > 1 else ''))


if __name__ == '__main__':
    main()
