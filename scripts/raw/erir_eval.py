"""按报告 Table 2 的协议评估:RAW 域 SSIM / PSNR,degradation level 1/2/3,另给出"未处理输入"一行作基线。
测试集:干净的 512x512x4 packed 块(prep_raw.py 输出)在线退化(固定种子,可复现)。
注意:报告的测试集(140 张,多款手机)是官方数据,与你自己的测试块不同,数值不能直接和论文逐位对比;
SSIM 的窗口等细节报告未给出,用的是常见设置(见 raw_metrics.py)。

用法:
  python scripts/raw/erir_eval.py options/train/NAFNetTiny/erirnet_t.yml --ckpt erir_tiny_stage3_best.pth --glob "datasets/raw_patches/test/*.npy"
  (rawir 数据集:--glob datasets/rawir/lists/test.txt,yml 里写 raw_max: 4095)
  python scripts/raw/erir_eval.py ... --ckpt identity     # 不加载网络,只看输入基线
"""
import argparse, yaml, numpy as np
import _common  # noqa
from raw_utils import load_packed, expand_files
from raw_metrics import psnr, ssim
from erir_degrade import make_degrader
from erir_infer import restore_packed

REPORT = {   # NTIRE 2025 RAWIR 报告 Table 2:(SSIM, PSNR) 依次为 level 1/2/3(官方 140 张测试图)
    'Test images (input)': [(0.953, 39.56), (0.931, 35.30), (0.907, 33.03)],
    'NAFNet baseline': [(0.983, 43.50), (0.972, 39.70), (0.962, 37.49)],
    'Samsung AI ERIRNet-T (efficient)': [(0.991, 45.10), (0.980, 40.82), (0.971, 38.46)],
    'Samsung AI ERIRNet-S (general)': [(0.993, 46.04), (0.985, 42.25), (0.978, 40.10)],
}


def evaluate(net_fn, files, degrade_cfg, n_max=None, tile=0, halo=32, seed=1234, max_val=65535.0):
    """返回 {'input': [(ssim,psnr)x3], 'model': [...]}。net_fn: ndarray[1,4,H,W] -> ndarray[1,4,H,W]"""
    base = {k: v for k, v in (degrade_cfg or {}).items() if k != 'levels'}
    out = {'input': [], 'model': []}
    for L in (1, 2, 3):
        D = make_degrader(dict(base, levels=[L]))
        acc = {'input': [], 'model': []}
        for i, f in enumerate(files[:n_max]):
            clean = load_packed(f, max_val)
            noisy = D(clean, np.random.default_rng(seed + i), level=L)
            restored = np.clip(restore_packed(net_fn, noisy, tile, halo), 0, 1)
            for k, v in (('input', np.clip(noisy, 0, 1)), ('model', restored)):
                acc[k].append((ssim(v, clean), min(psnr(v, clean), 100.0)))     # 无退化的样本 PSNR 为 inf,按 100 dB 封顶
        for k in out:
            out[k].append(tuple(np.mean(acc[k], axis=0)))
    return out


def fmt(rows):
    s = f'{"":36s}{"Level 1":>16s}{"Level 2":>16s}{"Level 3":>16s}\n'
    for name, v in rows.items():
        s += f'{name:36s}' + ''.join(f'{a:>8.3f} / {b:5.2f}' for a, b in v) + '\n'
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cfg'); ap.add_argument('--ckpt', required=True)
    ap.add_argument('--model', default=None); ap.add_argument('--glob', required=True)
    ap.add_argument('--n', type=int, default=None); ap.add_argument('--tile', type=int, default=0)
    ap.add_argument('--max-val', type=float, default=None, help='归一化分母;默认取 yml 的 data.raw_max(rawir 为 4095)')
    A = ap.parse_args()
    cfg = yaml.safe_load(open(A.cfg))
    files = expand_files(A.glob)
    assert files, '没有找到测试块'
    if A.ckpt == 'identity':
        fn = lambda x: x
    else:
        import torch
        from ERIRNetT_arch import build_erirnet
        preset = A.model or cfg['student'].get('preset', 'tiny')
        net = build_erirnet(preset)
        net.load_state_dict(torch.load(A.ckpt, map_location='cpu'))
        net.eval()

        @torch.no_grad()
        def fn(x):
            return net(torch.from_numpy(x)).numpy()
    res = evaluate(fn, files, cfg['data'].get('degrade', {}), A.n, A.tile, max_val=A.max_val or cfg['data'].get('raw_max', 65535))
    print('本项目(你的测试块):')
    print(fmt({'Input (no restoration)': res['input'], f'Model {A.ckpt}': res['model']}))
    print('报告 Table 2(官方 140 张测试图,SSIM / PSNR,仅供参考):')
    print(fmt(REPORT))


if __name__ == '__main__':
    main()
