"""ERIRNet 近似重建的推理:读取线性 RAW(RGGB,BLC 后归一化)-> pack -> 网络 -> unpack -> 保存。

numpy 部分(restore_packed / restore_raw)不依赖 torch,分块逻辑有单元测试(test_erir_logic.py)。
torch 部分(加载权重、跑网络、导出 ONNX)尚未运行过。

用法:
  python scripts/raw/erir_infer.py --ckpt erir_tiny_stage3_best.pth --preset tiny --in frame.npy --out restored.npy
  python scripts/raw/erir_infer.py --ckpt erir_tiny_stage3_best.pth --preset tiny --in frame.dng --tile 0      # 整帧推理
  python scripts/raw/erir_infer.py --ckpt erir_tiny_stage3_best.pth --preset tiny --export-onnx erirnet_t.onnx --onnx-size 256

分块说明:网络含 SCA(全局平均池化)时,分块结果与整帧结果不会逐像素一致(每块用本块统计);--tile 0 做整帧推理可得到
与训练一致的行为。感受野很大(U 形多次下采样),halo 要够大才能压低块间差异;请用 --check 在你的帧上实测。
"""
import argparse
import numpy as np
import _common  # noqa
from raw_utils import pack_rggb, unpack_rggb


def restore_packed(net_fn, p, tile=256, halo=32, mult=8):
    """p: [4,h,w] float32 packed RGGB。net_fn: ndarray[1,4,H,W] -> ndarray[1,4,H,W]。
    tile<=0 或图像小于一个 tile:整帧推理。tile、halo 须为 mult(网络下采样倍数,tiny 为 8)的倍数。"""
    _, h, w = p.shape
    if tile <= 0 or (h <= tile and w <= tile):
        return net_fn(p[None])[0]
    assert tile % mult == 0 and halo % mult == 0
    ph, pw = (-h) % tile, (-w) % tile
    assert halo + max(ph, pw) < min(h, w), '图像太小,无法做 reflect 补边;请用 --tile 0'
    pp = np.pad(p, ((0, 0), (halo, halo + ph), (halo, halo + pw)), mode='reflect')
    out = np.zeros((4, h + ph, w + pw), np.float32)
    T = tile + 2 * halo
    for y in range(0, h + ph, tile):
        for x in range(0, w + pw, tile):
            r = net_fn(pp[None, :, y:y + T, x:x + T])[0]
            out[:, y:y + tile, x:x + tile] = r[:, halo:halo + tile, halo:halo + tile]
    return out[:, :h, :w]


def restore_raw(net_fn, raw, tile=256, halo=32, clip=True):
    """raw: [H,W] 线性、RGGB、H/W 为偶数。返回同尺寸的复原结果。"""
    assert raw.shape[0] % 2 == 0 and raw.shape[1] % 2 == 0
    out = unpack_rggb(restore_packed(net_fn, pack_rggb(raw.astype(np.float32)), tile, halo))
    return np.clip(out, 0, 1) if clip else out


def main():
    import torch
    from ERIRNetT_arch import build_erirnet
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True); ap.add_argument('--preset', default='tiny')
    ap.add_argument('--in', dest='inp'); ap.add_argument('--out', default='restored.npy')
    ap.add_argument('--tile', type=int, default=256, help='packed 像素;0=整帧')
    ap.add_argument('--halo', type=int, default=32)
    ap.add_argument('--check', action='store_true', help='同时跑整帧,打印分块与整帧的最大差')
    ap.add_argument('--export-onnx'); ap.add_argument('--onnx-size', type=int, default=256)
    A = ap.parse_args()
    net = build_erirnet(A.preset)
    net.load_state_dict(torch.load(A.ckpt, map_location='cpu'))
    net.eval()
    if A.export_onnx:
        torch.onnx.export(net, torch.zeros(1, 4, A.onnx_size, A.onnx_size), A.export_onnx, opset_version=13,
                          input_names=['raw4'], output_names=['restored4'])
        print('exported', A.export_onnx, '(固定输入尺寸', A.onnx_size, ')')
        return

    @torch.no_grad()
    def fn(x):
        return net(torch.from_numpy(x)).numpy()

    if A.inp.lower().endswith('.npy'):
        raw = np.load(A.inp).astype(np.float32)
    else:
        from prep_raw import load_dng
        raw = load_dng(A.inp)                                   # 已 BLC+归一化+裁到 RGGB
    out = restore_raw(fn, raw, A.tile, A.halo)
    np.save(A.out, out)
    print('saved', A.out, out.shape)
    if A.check and A.tile > 0:
        full = restore_raw(fn, raw, 0)
        print('分块 vs 整帧 最大差 =', float(np.abs(out - full).max()))


if __name__ == '__main__':
    main()
