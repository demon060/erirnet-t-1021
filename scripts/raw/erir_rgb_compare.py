#!/usr/bin/env python3
"""用我们训练的 ERIRNet-T(例如蒸馏后的 erir_tiny_stage3_best.pth)对一张 RGB PNG 降噪,并和原图比较。

重要:ERIRNet 的输入是"线性 RGGB RAW(packed 4 通道)",不能直接吃 RGB PNG。这里用"桥接"近似:
  sRGB -> 反 gamma 得到线性 RGB -> 重新做 RGGB 马赛克 -> (可选整体增益) -> ERIRNet -> 回到 RGB
回到 RGB 有两种方式(--mode):
  residual : 取网络输出与输入之差 Δ(网络估计的噪声),双线性插值到三个通道后加到原图的线性 RGB 上。保留原图细节,默认。
  full     : 直接对网络输出做双线性去马赛克。更"纯",但重新马赛克再去马赛克本身会损失分辨率(脚本会单独报告这部分损失)。
  both     : 两种都跑。

结果解读的陷阱(我用合成噪声测过):
  * "重新马赛克 + 双线性去马赛克"本身就会平滑噪声(也会损失细节),所以 full 模式的降噪量里有一部分不是网络做的。
    程序会同时输出"无网络的桥接基线"(bridge_only)的指标,网络的贡献 = full 相对 bridge_only 的额外改善。
  * residual 模式只能修正"网络在 RAW 采样点上看到的噪声",再插值到其余位置。如果 PNG 里的噪声是逐像素独立的,
    它降得很少;如果噪声已被相机的去马赛克插值而空间相关,它会好一些。哪种更合适要看你的图。

这是近似,不是正确的使用方式。PNG 已经过相机 ISP:噪声被去马赛克插值、色彩矩阵、gamma/色调曲线改变过,
负噪声被截断成 0,和我们训练时的"线性 RAW 上的泊松-高斯噪声"有差距。因此效果可能偏弱或不稳定;
真正的评估应当用传感器的 RAW(erir_infer.py)。本程序适合"快速看一下模型在你这张图上大概会怎样"。

用法(在 NAFNet 仓库根目录,虚拟环境已激活):
  python scripts/raw/erir_rgb_compare.py --input low.png --ckpt erir_tiny_stage3_best.pth
  python scripts/raw/erir_rgb_compare.py --input low.png --ckpt erir_tiny_stage3_best.pth --mode full
  python scripts/raw/erir_rgb_compare.py --input low.png --ckpt erir_tiny_stage1_best.pth --tag stage1     # 与 stage 3 对比
  python scripts/raw/erir_rgb_compare.py --input low.png --ckpt erir_tiny_stage3_best.pth --gain 4        # 手动增益
"""
import argparse
import os
import sys

import numpy as np

import _common  # noqa  (把 basicsr/utils、archs、data 加入 sys.path)
from raw_utils import pack_rggb, unpack_rggb
from erir_infer import restore_packed
from viz_raw import bilinear_demosaic
from denoise_compare_rgb import read_rgb, write_rgb, compute_metrics, save_visuals, luma


# ------------------------------------------------------------------ 色彩空间
def srgb_to_linear(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


TRANSFER = {
    'srgb': (srgb_to_linear, linear_to_srgb),
    'gamma22': (lambda x: np.clip(x, 0, 1) ** 2.2, lambda x: np.clip(x, 0, 1) ** (1 / 2.2)),
    'none': (lambda x: np.clip(x, 0, 1), lambda x: np.clip(x, 0, 1)),
}


def mosaic_rggb(rgb):
    """[H,W,3] -> [H,W] RGGB(H、W 为偶数)。"""
    raw = np.empty(rgb.shape[:2], rgb.dtype)
    raw[0::2, 0::2] = rgb[0::2, 0::2, 0]
    raw[0::2, 1::2] = rgb[0::2, 1::2, 1]
    raw[1::2, 0::2] = rgb[1::2, 0::2, 1]
    raw[1::2, 1::2] = rgb[1::2, 1::2, 2]
    return raw


def demosaic(raw):
    return bilinear_demosaic(raw.astype(np.float64)).astype(np.float32)


def choose_gain(lin, target_mean, max_gain=16.0):
    """整体增益:把线性亮度均值提到 target_mean,但不让 99.9% 分位的像素超过 1(避免高光被截断)。"""
    y = luma(lin)
    m = float(y.mean())
    if m <= 0:
        return 1.0
    g = target_mean / m
    p = float(np.quantile(lin, 0.999))
    if p > 0:
        g = min(g, 1.0 / p)
    return float(min(max(g, 1.0), max_gain))


# ------------------------------------------------------------------ 桥接主体(只依赖 numpy,net_fn 可替换成假网络做测试)
def bridge_denoise(rgb, net_fn, mode='residual', transfer='srgb', gain=1.0, tile=0, halo=32):
    """rgb: float32 [H,W,3] sRGB [0,1];net_fn: ndarray[1,4,h,w] -> ndarray[1,4,h,w]。
    返回 dict: {模式名: 降噪后的 sRGB 图},以及 'bridge_only'(重新马赛克再去马赛克、不经网络的结果,用来量化桥接本身的损失)。"""
    to_lin, to_srgb = TRANSFER[transfer]
    H, W = rgb.shape[:2]
    pad_h, pad_w = H % 2, W % 2
    if pad_h or pad_w:
        rgb = np.pad(rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode='reflect')
    lin = to_lin(rgb).astype(np.float32)
    raw = mosaic_rggb(np.clip(lin * gain, 0, 1))
    net_in = pack_rggb(raw)
    net_out = restore_packed(net_fn, net_in.astype(np.float32), tile, halo)
    raw_out = unpack_rggb(net_out.astype(np.float32))
    results = {}
    if mode in ('residual', 'both'):
        delta = (raw_out - raw).astype(np.float32)                       # 网络估计的噪声(RAW 各采样点)
        delta_rgb = demosaic(delta)                                       # 线性操作:把噪声估计插值到三个通道
        results['residual'] = to_srgb(np.clip(lin + delta_rgb / gain, 0, 1))
    if mode in ('full', 'both'):
        results['full'] = to_srgb(np.clip(demosaic(np.clip(raw_out, 0, 1)) / gain, 0, 1))
    results['bridge_only'] = to_srgb(np.clip(demosaic(raw) / gain, 0, 1))
    return {k: v[:H, :W] for k, v in results.items()}


# ------------------------------------------------------------------ 加载模型(依赖 torch)
def load_net_fn(ckpt, preset):
    import torch
    from ERIRNetT_arch import build_erirnet
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = build_erirnet(preset)
    sd = torch.load(ckpt, map_location='cpu')
    sd = sd.get('params', sd) if isinstance(sd, dict) else sd
    res = net.load_state_dict({(k[7:] if k.startswith('module.') else k): v for k, v in sd.items()}, strict=False)
    if res.missing_keys or res.unexpected_keys:
        print(f'[警告] 权重与 {preset} 预设不完全匹配: missing {len(res.missing_keys)}, unexpected {len(res.unexpected_keys)};'
              f'请确认 --preset 与训练时一致(tiny/small)。')
    net.to(dev).eval()
    n_par = sum(p.numel() for p in net.parameters())
    print(f'模型: {preset}, {n_par / 1e3:.1f}K 参数, 设备 {dev}, 权重 {ckpt}')

    @torch.no_grad()
    def fn(x):
        return net(torch.from_numpy(x).to(dev)).float().cpu().numpy()
    return fn


def main():
    ap = argparse.ArgumentParser(description='用 ERIRNet-T 对 RGB PNG 降噪并比较(桥接近似)')
    ap.add_argument('--input', required=True)
    ap.add_argument('--ckpt', required=True, help='例如 erir_tiny_stage3_best.pth')
    ap.add_argument('--preset', default='tiny', choices=['tiny', 'small'])
    ap.add_argument('--mode', default='both', choices=['residual', 'full', 'both'])
    ap.add_argument('--transfer', default='srgb', choices=list(TRANSFER), help='PNG 的传递函数:srgb / gamma22 / none(已是线性)')
    ap.add_argument('--gain', type=float, default=None, help='手动整体增益;不给则自动')
    ap.add_argument('--target-mean', type=float, default=0.08, help='自动增益:把线性亮度均值提到这个值')
    ap.add_argument('--no-auto-gain', action='store_true')
    ap.add_argument('--tile', type=int, default=0, help='>0 时分块(packed 像素),整帧 1080P 一般不需要')
    ap.add_argument('--out-dir', default='erir_rgb_out')
    ap.add_argument('--tag', default='erirnet', help='输出文件名里的标记,便于区分 stage1/stage3')
    A = ap.parse_args()

    rgb = read_rgb(A.input)
    to_lin, _ = TRANSFER[A.transfer]
    lin = to_lin(rgb)
    if A.gain is not None:
        gain = A.gain
    elif A.no_auto_gain:
        gain = 1.0
    else:
        gain = choose_gain(lin, A.target_mean)
    print(f'输入 {A.input} {rgb.shape[1]}x{rgb.shape[0]};线性亮度均值 {luma(lin).mean():.4f};整体增益 x{gain:.2f}')
    fn = load_net_fn(A.ckpt, A.preset)
    res = bridge_denoise(rgb, fn, A.mode, A.transfer, gain, A.tile)

    os.makedirs(A.out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(A.input))[0]
    bo = res.pop('bridge_only')
    from denoise_compare_rgb import psnr
    print(f'\n无网络的桥接基线(重新马赛克再双线性去马赛克)相对原图 PSNR {psnr(rgb, bo):.2f} dB。'
          f'它自己也会平滑噪声和细节;网络的贡献要看各模式相对这条基线的额外改善。')
    write_rgb(os.path.join(A.out_dir, f'{stem}_bridge_only_denoised.png'), bo)
    mb = compute_metrics(rgb, bo)
    print(f'\n=== bridge_only(无网络基线) ===\n  噪声估计σ {mb["噪声估计σ(原图,8bit刻度)"]:.3f} -> {mb["噪声估计σ(降噪,8bit刻度)"]:.3f};'
          f'强边缘梯度保留 {100 * mb["强边缘梯度保留率"]:.0f}%')
    for name, den in res.items():
        tag = f'{stem}_{A.tag}_{name}'
        write_rgb(os.path.join(A.out_dir, f'{tag}_denoised.png'), den)
        m = compute_metrics(rgb, den)
        print(f'\n=== {name} ===')
        for k, v in m.items():
            print(f'  {k:<30s} {v:10.4f}')
        s0, s1 = m['噪声估计σ(原图,8bit刻度)'], m['噪声估计σ(降噪,8bit刻度)']
        print(f'  噪声估计下降 {100 * (1 - s1 / s0):.1f}%;强边缘梯度保留 {100 * m["强边缘梯度保留率"]:.0f}%')
        save_visuals(rgb, den, A.out_dir, tag)
    print(f'\n结果在 {A.out_dir}/:*_denoised.png(降噪图)、*_compare.png(左原图右降噪,低光图已提亮仅用于显示)、'
          f'*_crops.png(放大裁剪)、*_diff.png(差异)')


if __name__ == '__main__':
    main()
