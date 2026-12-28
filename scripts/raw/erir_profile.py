"""实例化 ERIRNet 并统计参数量 / MAC / 延迟,用于核对与论文 Table 9 的差异(依赖 torch,我的环境无 torch,未运行过)。
论文 Table 9:ERIRNet-S 4.97M / 23.79 GMac;ERIRNet-T 0.19M / 10.98 GMac(输入 512x512x4)。
我的解析统计(erirnet_count.py)中 T 为 6.98 GMAC,与论文有差距。本脚本给出三种口径,便于判断差距来源:
  conv-exact : 卷积按输出像素计、转置卷积按输入像素计(数学上的精确 MAC)
  tconv-x4   : 转置卷积按输出像素数计(部分工具这样统计,会比精确值大;我未核实具体是哪个工具)
  ptflops/thop: 若已安装则直接调用对比("GMac" 这个单位写法与 ptflops 的输出相似,这只是猜测)
用法: python scripts/raw/erir_profile.py --preset tiny [--size 512] [--bench]
显存探测: python scripts/raw/erir_profile.py --preset tiny --size 512 --train-mem [--amp] [--checkpoint]"""
import argparse, time, torch, torch.nn as nn
import _common  # noqa
from ERIRNetT_arch import build_erirnet


def count_macs(net, x):
    exact = [0]
    x4 = [0]

    def hook(m, inp, out):
        if isinstance(m, nn.ConvTranspose2d):
            n_in = inp[0].shape[2] * inp[0].shape[3] * inp[0].shape[0]
            mac = n_in * m.in_channels * (m.out_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]
            exact[0] += mac
            x4[0] += out.numel() * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]
        else:
            mac = out.numel() * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]
            exact[0] += mac
            x4[0] += mac
    hs = [m.register_forward_hook(hook) for m in net.modules() if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d))]
    with torch.no_grad():
        net(x)
    for h in hs:
        h.remove()
    return exact[0], x4[0]


def probe_train_memory(preset, size, batches, amp, ckpt):
    """对每个 batch 跑一次完整的 前向+反向,打印显存峰值;OOM 时标记。用来在训练前选 batch/patch/accum。"""
    dev = 'cuda'
    for b in batches:
        net = build_erirnet(preset, use_checkpoint=ckpt).to(dev).train()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            x, y = torch.rand(b, 4, size, size, device=dev), torch.rand(b, 4, size, size, device=dev)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
                pred = net(x)
            ((pred.float() - y).abs().mean()).backward()
            torch.cuda.synchronize()
            print(f'batch {b:>3} @ {size}x{size}: 峰值 {torch.cuda.max_memory_allocated() / 2**30:6.2f} GiB')
        except torch.OutOfMemoryError:
            print(f'batch {b:>3} @ {size}x{size}: OOM')
        finally:
            del net
            torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train-mem', action='store_true', help='探测训练显存峰值(需要 GPU)')
    ap.add_argument('--batches', type=int, nargs='+', default=[1, 2, 4, 8, 16])
    ap.add_argument('--amp', action='store_true'); ap.add_argument('--checkpoint', action='store_true')
    ap.add_argument('--preset', default='tiny'); ap.add_argument('--size', type=int, default=512)
    ap.add_argument('--bench', action='store_true')
    A = ap.parse_args()
    if A.train_mem:
        probe_train_memory(A.preset, A.size, A.batches, A.amp, A.checkpoint)
        return
    net = build_erirnet(A.preset).eval()
    x = torch.zeros(1, 4, A.size, A.size)
    params = sum(p.numel() for p in net.parameters())
    ex, x4 = count_macs(net, x)
    print(f'{A.preset}: 参数 {params / 1e6:.4f}M  (效率赛道上限 0.2M)')
    print(f'  MAC conv-exact {ex / 1e9:.2f} G   tconv-x4 {x4 / 1e9:.2f} G   (输入 {A.size}x{A.size}x4)')
    try:
        from ptflops import get_model_complexity_info
        macs, _ = get_model_complexity_info(net, (4, A.size, A.size), as_strings=False, print_per_layer_stat=False, verbose=False)
        print(f'  ptflops: {macs / 1e9:.2f} GMac')
    except Exception as e:
        print('  ptflops 不可用:', type(e).__name__)
    try:
        from thop import profile
        macs, _ = profile(net, inputs=(x,), verbose=False)
        print(f'  thop: {macs / 1e9:.2f} GMac')
    except Exception as e:
        print('  thop 不可用:', type(e).__name__)
    if A.bench:
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        net, x = net.to(dev), x.to(dev)
        with torch.no_grad():
            for _ in range(5):
                net(x)
            if dev == 'cuda':
                torch.cuda.synchronize()
            t = time.time()
            for _ in range(20):
                net(x)
            if dev == 'cuda':
                torch.cuda.synchronize()
        print(f'  延迟 {(time.time() - t) / 20 * 1000:.2f} ms/帧 ({dev})')


if __name__ == '__main__':
    main()
