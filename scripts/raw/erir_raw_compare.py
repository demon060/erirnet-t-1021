#!/usr/bin/env python3
"""用我们训练的 ERIRNet-T(例如蒸馏后的 erir_tiny_stage3_best.pth)对一张 RGGB RAW 低光图降噪,并和原图比较。

支持的输入(--input):
  .npy            [H,W] 的 RGGB 马赛克,或 packed [4,h,w] / [h,w,4];整数按原始码值(需 --black/--bits),浮点且最大值<=1.5 视为已归一化
  .raw .bin       二进制:--width --height --bits,--packing unpacked16(默认,16 位容器小端)/ mipi10 / mipi12
  .png .tif       单通道 16 位的马赛克图
  .dng .arw ...   需要 rawpy(会自动做黑电平/白电平校正,并裁成 RGGB)
关键参数:--black(黑电平,标量或 R,G1,G2,B 四个值)、--bits 或 --white(白电平)。黑电平不对,结果会明显变差。

用法(在 NAFNet 仓库根目录,虚拟环境已激活):
  python scripts/raw/erir_raw_compare.py --input low.raw --width 1920 --height 1080 --bits 12 --black 256 \\
      --ckpt erir_tiny_stage3_best.pth
  python scripts/raw/erir_raw_compare.py --input low.npy --black 64 --bits 10 \\
      --ckpt erir_tiny_stage1_best.pth erir_tiny_stage3_best.pth          # 一次比较两个权重
  python scripts/raw/erir_raw_compare.py --input low.dng --ckpt erir_tiny_stage3_best.pth

输出(--out-dir,默认 erir_raw_out):*_denoised.npy(归一化浮点)、可选 *_denoised.raw(--save-raw,与输入同码值范围的 uint16)、
*_compare.png(左原图右降噪,已 WB+提亮+gamma,仅用于显示)、*_crops.png(放大裁剪)、*_diff.png。

模型是在"合成泊松-高斯噪声 + 手机 RAW 干净图"上训练的,不知道你传感器的噪声水平;效果以目视为准。
"""
import argparse
import os
import sys

import numpy as np

import _common  # noqa
from raw_utils import pack_rggb, unpack_rggb, to_chw
from erir_infer import restore_packed
from viz_raw import bilinear_demosaic
from denoise_compare_rgb import write_rgb, up, pick_crops, immerkaer_sigma, laplacian_var, edge_strength_ratio, _ssim_gray, psnr

PATTERN_SHIFT = {'RGGB': (0, 0), 'GRBG': (0, 1), 'GBRG': (1, 0), 'BGGR': (1, 1)}


# ------------------------------------------------------------------ 读取与解包
def unpack_mipi10(buf, width, height, stride=None):
    stride = stride or width * 5 // 4
    a = np.frombuffer(buf, np.uint8)[:stride * height].reshape(height, stride)[:, :width * 5 // 4].reshape(height, width // 4, 5).astype(np.uint16)
    out = np.empty((height, width // 4, 4), np.uint16)
    for i in range(4):
        out[:, :, i] = (a[:, :, i] << 2) | ((a[:, :, 4] >> (2 * i)) & 3)
    return out.reshape(height, width)


def unpack_mipi12(buf, width, height, stride=None):
    stride = stride or width * 3 // 2
    a = np.frombuffer(buf, np.uint8)[:stride * height].reshape(height, stride)[:, :width * 3 // 2].reshape(height, width // 2, 3).astype(np.uint16)
    out = np.empty((height, width // 2, 2), np.uint16)
    out[:, :, 0] = (a[:, :, 0] << 4) | (a[:, :, 2] & 0xF)
    out[:, :, 1] = (a[:, :, 1] << 4) | (a[:, :, 2] >> 4)
    return out.reshape(height, width)


def read_binary(path, width, height, bits, packing='unpacked16', big_endian=False, msb_aligned=False, stride=None):
    buf = open(path, 'rb').read()
    if packing == 'mipi10':
        return unpack_mipi10(buf, width, height, stride)
    if packing == 'mipi12':
        return unpack_mipi12(buf, width, height, stride)
    dt = '>u2' if big_endian else '<u2'
    n = width * height
    if len(buf) < n * 2:
        raise ValueError(f'文件太小: {len(buf)} 字节,按 {width}x{height} 16 位容器需要 {n * 2} 字节;格式是不是 mipi10/mipi12?')
    a = np.frombuffer(buf, dt, count=n).reshape(height, width).astype(np.uint16)
    return (a >> (16 - bits)) if msb_aligned else a


def parse_black(text, shape_hint=None):
    if text is None:
        return None
    v = [float(t) for t in str(text).split(',')]
    if len(v) not in (1, 4):
        raise ValueError('--black 需要 1 个值或 4 个值(R,G1,G2,B)')
    return v


def crop_to_rggb(a, pattern):
    dy, dx = PATTERN_SHIFT[pattern]
    a = a[dy:, dx:]
    return a[:a.shape[0] // 2 * 2, :a.shape[1] // 2 * 2]


def black_plane(shape, black):
    """按 RGGB 站位(R,G1,G2,B)生成逐像素黑电平图。"""
    b = np.zeros(shape, np.float32)
    v = black if len(black) == 4 else black * 4
    b[0::2, 0::2], b[0::2, 1::2], b[1::2, 0::2], b[1::2, 1::2] = v
    return b


def load_raw_image(path, a):
    """返回 (norm, meta):norm 为 float32 [H,W] RGGB,已扣黑电平并按 (white-black) 归一化(**不截断负值**,与训练一致)。"""
    ext = os.path.splitext(path)[1].lower()
    if ext in ('.dng', '.arw', '.nef', '.cr2', '.raf'):
        from prep_raw import load_dng
        norm = load_dng(path)
        return norm.astype(np.float32), {'black': None, 'white': None, 'codes': None}
    if ext == '.npy':
        arr = np.load(path)
        if arr.ndim == 3:
            arr = unpack_rggb(to_chw(arr))
        elif arr.ndim != 2:
            raise ValueError(f'无法识别的 npy 形状 {arr.shape}')
    elif ext in ('.png', '.tif', '.tiff'):
        import cv2
        arr = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
        if arr is None or arr.ndim != 2:
            raise ValueError('PNG/TIFF 必须是单通道的马赛克图')
    else:
        if not (a.width and a.height):
            raise ValueError('二进制 RAW 需要 --width 和 --height')
        arr = read_binary(path, a.width, a.height, a.bits or 16, a.packing, a.big_endian, a.msb_aligned, a.stride)
    arr = crop_to_rggb(arr, a.pattern)
    is_norm = np.issubdtype(arr.dtype, np.floating) and float(arr.max()) <= 1.5
    if is_norm:
        return arr.astype(np.float32), {'black': None, 'white': None, 'codes': None}
    codes = arr.astype(np.float32)
    white = a.white or (2 ** a.bits - 1 if a.bits else None)
    if white is None:
        white = float(2 ** int(np.ceil(np.log2(float(codes.max()) + 1))) - 1)
        print(f'[提示] 没给 --bits/--white,按最大码值 {codes.max():.0f} 推断白电平 {white:.0f}(最好显式指定)')
    black = parse_black(a.black)
    if black is None:
        black = [0.0]
        print('[警告] 没给 --black,按 0 处理。低光 RAW 的黑电平通常不为 0(例如 10 位 64、12 位 256),黑电平错了结果会明显变差。')
    bp = black_plane(codes.shape, black)
    norm = (codes - bp) / (white - bp)
    return norm.astype(np.float32), {'black': bp, 'white': white, 'codes': codes}


# ------------------------------------------------------------------ 指标与可视化
def packed_planes(norm):
    p = pack_rggb(norm)                      # R,G1,G2,B
    return p, (p[1] + p[2]) / 2


def g_diff_sigma(p):
    """用两个绿通道之差估计噪声标准差(归一化单位)。"""
    d = (p[1] - p[2]).ravel()
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2))


def raw_metrics(orig, den):
    po, go = packed_planes(orig)
    pd, gd = packed_planes(den)
    mean_o, mean_d = po.reshape(4, -1).mean(1), pd.reshape(4, -1).mean(1)
    step = max(1, int(round(max(go.shape) / 640)))
    return {
        'G1-G2 噪声估计σ(原图,归一化)': g_diff_sigma(po), 'G1-G2 噪声估计σ(降噪,归一化)': g_diff_sigma(pd),
        'Immerkaer 噪声估计σ(原图,归一化)': immerkaer_sigma(np.clip(go, 0, 1)) / 255.0,
        'Immerkaer 噪声估计σ(降噪,归一化)': immerkaer_sigma(np.clip(gd, 0, 1)) / 255.0,
        '各通道均值比(降噪/原图) R': float(mean_d[0] / max(mean_o[0], 1e-9)), 'G1': float(mean_d[1] / max(mean_o[1], 1e-9)),
        'G2': float(mean_d[2] / max(mean_o[2], 1e-9)), 'B': float(mean_d[3] / max(mean_o[3], 1e-9)),
        'G 通道拉普拉斯方差比': laplacian_var(np.clip(gd, 0, 1)) / max(laplacian_var(np.clip(go, 0, 1)), 1e-18),
        'G 通道强边缘梯度保留率': edge_strength_ratio(np.clip(go, 0, 1), np.clip(gd, 0, 1)),
        '降噪 vs 原图 PSNR(改动量,峰值 1)': psnr(np.clip(orig, 0, 1), np.clip(den, 0, 1)),
        '降噪 vs 原图 SSIM(改动量)': _ssim_gray(go[::step, ::step], gd[::step, ::step]),
    }


def to_display(norm, wb, gain):
    """RAW(归一化,线性)-> 显示用 RGB:双线性去马赛克,白平衡(仅显示),整体增益,gamma。"""
    rgb = bilinear_demosaic(np.clip(norm, 0, 1).astype(np.float64)).astype(np.float32)
    rgb = rgb * np.array(wb, np.float32)
    return np.clip(rgb * gain, 0, 1) ** (1 / 2.2)


def display_params(orig, wb_arg, target=0.18):
    rgb = bilinear_demosaic(np.clip(orig, 0, 1).astype(np.float64))
    m = rgb.reshape(-1, 3).mean(0)
    if wb_arg == 'none':
        wb = (1.0, 1.0, 1.0)
    elif wb_arg == 'auto':
        wb = (float(m[1] / max(m[0], 1e-9)), 1.0, float(m[1] / max(m[2], 1e-9)))      # 灰世界,只用于显示
    else:
        wb = tuple(float(t) for t in wb_arg.split(','))
    y = float((rgb * np.array(wb)).mean())
    gain = float(min(max(target / max(y, 1e-9), 1.0), 64.0))
    return wb, gain


def save_visuals(orig, den, out_dir, stem, wb, gain, size=192, zoom=3, diff_gain=16.0):
    ov, dv = to_display(orig, wb, gain), to_display(den, wb, gain)
    write_rgb(os.path.join(out_dir, f'{stem}_compare.png'), np.concatenate([ov, dv], axis=1))
    diff = np.abs(bilinear_demosaic(np.clip(orig, 0, 1).astype(np.float64)) - bilinear_demosaic(np.clip(den, 0, 1).astype(np.float64)))
    write_rgb(os.path.join(out_dir, f'{stem}_diff.png'), np.clip(diff * diff_gain * gain, 0, 1).astype(np.float32) ** (1 / 2.2))
    rows = []
    for (y, x) in pick_crops(ov, size):
        a_, b_ = ov[y:y + size, x:x + size], dv[y:y + size, x:x + size]
        rows.append(np.concatenate([up(a_, zoom), np.ones((size * zoom, 8, 3), np.float32), up(b_, zoom)], axis=1))
    if rows:
        sep = np.ones((8, rows[0].shape[1], 3), np.float32)
        stack = rows[0]
        for r in rows[1:]:
            stack = np.concatenate([stack, sep, r], axis=0)
        write_rgb(os.path.join(out_dir, f'{stem}_crops.png'), stack)


# ------------------------------------------------------------------ 降噪
def denoise_raw_norm(norm, net_fn, gain=1.0, tile=0, halo=32):
    """norm: [H,W] 归一化 RGGB(可含负值)。返回同尺寸降噪结果(不截断,保持与输入同一线性刻度)。"""
    x = pack_rggb(norm * gain).astype(np.float32)
    y = restore_packed(net_fn, x, tile, halo)
    return unpack_rggb(y.astype(np.float32)) / gain


def auto_gain(norm, target_mean, max_gain=16.0):
    m = float(np.clip(norm, 0, None).mean())
    p = float(np.quantile(np.clip(norm, 0, None), 0.999))
    g = target_mean / max(m, 1e-9)
    if p > 0:
        g = min(g, 1.0 / p)
    return float(min(max(g, 1.0), max_gain))


def main():
    ap = argparse.ArgumentParser(description='用 ERIRNet-T 对 RGGB RAW 降噪并和原图比较')
    ap.add_argument('--input', required=True)
    ap.add_argument('--ckpt', nargs='+', required=True, help='一个或多个权重(例如 stage1 与 stage3,会并排比较)')
    ap.add_argument('--preset', default='tiny', choices=['tiny', 'small'])
    ap.add_argument('--width', type=int); ap.add_argument('--height', type=int)
    ap.add_argument('--bits', type=int, help='位深(10/12/14/16)')
    ap.add_argument('--white', type=float, help='白电平码值;默认 2^bits-1')
    ap.add_argument('--black', default=None, help='黑电平码值;标量,或 R,G1,G2,B 四个值')
    ap.add_argument('--pattern', default='RGGB', choices=list(PATTERN_SHIFT))
    ap.add_argument('--packing', default='unpacked16', choices=['unpacked16', 'mipi10', 'mipi12'])
    ap.add_argument('--stride', type=int, default=None, help='每行字节数(有行填充时)')
    ap.add_argument('--big-endian', action='store_true'); ap.add_argument('--msb-aligned', action='store_true')
    ap.add_argument('--gain', type=float, default=1.0, help='送入网络前的整体增益(输出再除回)')
    ap.add_argument('--auto-gain', action='store_true'); ap.add_argument('--target-mean', type=float, default=0.08)
    ap.add_argument('--tile', type=int, default=0)
    ap.add_argument('--wb', default='auto', help="显示用白平衡:auto / none / r,g,b(只影响对比图)")
    ap.add_argument('--save-raw', action='store_true', help='同时输出 uint16 的降噪 RAW(码值范围与输入一致)')
    ap.add_argument('--out-dir', default='erir_raw_out')
    A = ap.parse_args()

    norm, meta = load_raw_image(A.input, A)
    H, W = norm.shape
    if meta['codes'] is not None:
        c = meta['codes']
        print(f'码值统计: min {c.min():.0f}  p0.1 {np.quantile(c, 0.001):.0f}  中位数 {np.median(c):.0f}  p99.9 {np.quantile(c, 0.999):.0f}  max {c.max():.0f};'
              f'白电平 {meta["white"]:.0f}。黑电平应略低于 p0.1 附近的暗部码值。')
    print(f'输入 {A.input}  {W}x{H}(RGGB);归一化后均值 {norm.mean():.5f},最小 {norm.min():.4f},最大 {norm.max():.4f}')
    gain = auto_gain(norm, A.target_mean) if A.auto_gain else A.gain
    print(f'整体增益 x{gain:.2f}')
    os.makedirs(A.out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(A.input))[0]
    wb, dgain = display_params(norm, A.wb)
    print(f'显示用:白平衡 {tuple(round(w, 2) for w in wb)},提亮 x{dgain:.1f}(只影响 png 对比图)')

    rows = {}
    for ck in A.ckpt:
        from erir_rgb_compare import load_net_fn
        fn = load_net_fn(ck, A.preset)
        den = denoise_raw_norm(norm, fn, gain, A.tile)
        tag = os.path.splitext(os.path.basename(ck))[0]
        np.save(os.path.join(A.out_dir, f'{stem}_{tag}_denoised.npy'), den.astype(np.float32))
        if A.save_raw and meta['codes'] is not None:
            bp = black_plane(den.shape, parse_black(A.black) or [0.0])
            out = np.clip(np.round(den * (meta['white'] - bp) + bp), 0, meta['white']).astype(np.uint16)
            out.tofile(os.path.join(A.out_dir, f'{stem}_{tag}_denoised.raw'))
        m = raw_metrics(norm, den)
        rows[tag] = m
        print(f'\n=== {tag} ===')
        for k, v in m.items():
            print(f'  {k:<36s} {v:10.5f}')
        s0, s1 = m['G1-G2 噪声估计σ(原图,归一化)'], m['G1-G2 噪声估计σ(降噪,归一化)']
        print(f'  -> G1-G2 噪声估计下降 {100 * (1 - s1 / s0):.1f}%;强边缘保留 {100 * m["G 通道强边缘梯度保留率"]:.0f}%')
        save_visuals(norm, den, A.out_dir, f'{stem}_{tag}', wb, dgain)
    if len(rows) > 1:
        keys = ['G1-G2 噪声估计σ(降噪,归一化)', 'G 通道强边缘梯度保留率', '降噪 vs 原图 PSNR(改动量,峰值 1)']
        print('\n权重对比:')
        print(f'  {"":38s}' + ''.join(f'{t[:26]:>28s}' for t in rows))
        for k in keys:
            print(f'  {k:<38s}' + ''.join(f'{rows[t][k]:>28.5f}' for t in rows))
    print(f'\n结果在 {A.out_dir}/(*_denoised.npy 为归一化浮点;*_compare.png 左原图右降噪)')


if __name__ == '__main__':
    main()
