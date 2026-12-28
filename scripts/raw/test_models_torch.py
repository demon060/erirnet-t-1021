#!/usr/bin/env python3
"""需要 torch 的冒烟测试(在你的环境里运行):确认 ERIRNet-T / ERIRNet-S / X-Restormer 教师能构建、前向、反向,
参数量与解析统计一致,梯度检查点不改变结果。训练前先跑它:  python scripts/raw/test_models_torch.py
(X-Restormer 需要 einops:pip install einops)"""
import sys
import torch
import _common  # noqa
from ERIRNetT_arch import build_erirnet
from erirnet_count import count


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def xrestormer_params(dim=48, nb=(2, 4, 4, 4), nref=4, hc=(1, 1, 1, 1), hs=(1, 2, 4, 8), inp=4, out=4,
                      dh=16, f=2.66, w=8, r=0.5):
    """X-Restormer 的参数量解析公式(bias=False,WithBias LayerNorm)。"""
    def block(d, c, s):
        h = int(d * f)
        inner = dh * s
        ow = int(w * r) + w
        return (4 * d * d + 27 * d + c) + 2 * (3 * d * h + 18 * h) + (3 * d * inner + inner * d + 2 * (2 * ow - 1) * dh) + 8 * d
    dims = [dim * 2 ** i for i in range(4)]
    P = inp * dim * 9 + sum(nb[i] * block(dims[i], hc[i], hs[i]) for i in range(4))
    P += sum(dims[i] * (dims[i] // 2) * 9 for i in (0, 1, 2)) + sum(dims[i] * dims[i] * 2 * 9 for i in (3, 2, 1))
    P += dims[3] * dims[2] + dims[2] * dims[1]
    P += nb[2] * block(dims[2], hc[2], hs[2]) + nb[1] * block(dims[1], hc[1], hs[1])
    P += nb[0] * block(dims[1], hc[0], hs[0]) + nref * block(dims[1], hc[0], hs[0]) + dims[1] * out * 9
    return P


def fwd_bwd(net, shape):
    x = torch.rand(*shape, requires_grad=False)
    net.train()
    y = net(x)
    assert y.shape == x.shape, (y.shape, x.shape)
    y.abs().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters() if p.requires_grad)


def check_ckpt_equal(make, shape, tol=1e-4):
    """同一份权重:开/关梯度检查点,输出和梯度必须一致。"""
    torch.manual_seed(0)
    a = make(False)
    for m in a.modules():                                   # NAF 块的 beta/gamma 初始为 0,先随机化,否则梯度比较没有意义
        if hasattr(m, 'beta') and hasattr(m, 'gamma'):
            torch.nn.init.normal_(m.beta, 0, 0.5)
            torch.nn.init.normal_(m.gamma, 0, 0.5)
    b = make(True)
    b.load_state_dict(a.state_dict())
    x = torch.rand(*shape)
    ya, yb = a.train()(x), b.train()(x)
    assert torch.allclose(ya, yb, atol=tol), float((ya - yb).abs().max())
    ya.abs().mean().backward(); yb.abs().mean().backward()
    for (n, pa), pb in zip(a.named_parameters(), b.parameters()):
        assert torch.allclose(pa.grad, pb.grad, atol=tol, rtol=1e-3), n


def main():
    # 1) ERIRNet-T / ERIRNet-S
    for preset in ('tiny', 'small'):
        net = build_erirnet(preset)
        P = n_params(net)
        from ERIRNetT_arch import PRESETS
        c = PRESETS[preset]
        Pa, _ = count(c['width'], tuple(c['enc_blk_nums']), c['middle_blk_num'], tuple(c['dec_blk_nums']),
                      c['dw_expand'], c['ffn_expand'], c.get('sca', False), channels=c.get('channels'))
        print(f'{preset}: 实例化参数 {P / 1e6:.4f}M,解析统计 {Pa / 1e6:.4f}M')
        assert abs(P - Pa) / Pa < 0.01, '实例化参数量与解析统计相差 >1%,说明网络结构与解析模型不一致'
        fwd_bwd(net, (2, 4, 64, 64))
        fwd_bwd(net, (1, 4, 70, 90))                                # 非 16 倍数的尺寸(内部反射补边)
        check_ckpt_equal(lambda ck, p=preset: build_erirnet(p, use_checkpoint=ck), (1, 4, 64, 64))
    print('ERIRNet-T / ERIRNet-S: 构建、前向、反向、梯度检查点一致性 OK')
    # 2) X-Restormer 教师
    try:
        from XRestormer_arch import XRestormer
    except Exception as e:
        print('X-Restormer 导入失败:', e); sys.exit(1)
    small = dict(dim=16, num_blocks=[1, 1, 1, 1], num_refinement_blocks=1, channel_heads=[1, 1, 1, 1], spatial_heads=[1, 1, 2, 2])
    net = XRestormer(**small)
    Pa = xrestormer_params(16, (1, 1, 1, 1), 1, (1, 1, 1, 1), (1, 1, 2, 2))
    print(f'X-Restormer(小配置): 实例化 {n_params(net)}  解析 {Pa}')
    assert n_params(net) == Pa, '移植版参数量与解析公式不一致'
    fwd_bwd(net, (1, 4, 64, 64))
    fwd_bwd(net, (1, 4, 70, 100))                                   # 非 64 倍数(内部反射补边)
    check_ckpt_equal(lambda ck: XRestormer(**small, use_checkpoint=ck), (1, 4, 64, 64))
    full = XRestormer()                                             # 默认(官方 __main__)配置
    print(f'X-Restormer(默认配置): {n_params(full) / 1e6:.2f}M 参数(解析 {xrestormer_params() / 1e6:.2f}M)')
    assert abs(n_params(full) - xrestormer_params()) < 10
    print('X-Restormer: 构建、前向、反向、补边、梯度检查点一致性 OK')
    print('ALL OK')


if __name__ == '__main__':
    main()
