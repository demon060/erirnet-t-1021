"""ERIRNet-T 近似重建的参数量 / MAC 解析统计(纯 Python,不依赖 torch)。
与 basicsr/models/archs/ERIRNetT_arch.py 的层结构逐层对应。
MAC 只统计卷积/反卷积(与 thop/ptflops 的口径一致);LayerNorm、门控乘法、加法、SCA 的 1x1 卷积(空间 1x1)忽略不计。
用法: python scripts/raw/erirnet_count.py [--search]"""
import argparse, itertools


def count(width=32, enc=(2, 2, 2), mid=2, dec=(2, 1, 1), dw_exp=1, ffn_exp=1, sca=False, norm='ln',
          in_ch=4, out_ch=4, H=512, W=512, channels=(32, 48, 64, 64), tconv_x4=False):
    """channels: 各级通道数(长度 = 级数+1,最后一项为最深层/中间层);为 None 时按 width 逐级翻倍。
    enc 由浅到深,dec 由深到浅。升采样按 ConvTranspose2d(k=2,s=2)统计;
    tconv_x4=True 时把转置卷积的 MAC 记为 4 倍(我理解 thop 一类工具按输出像素数统计会这样,未核实)。"""
    L = len(enc)
    ch = list(channels) if channels else [width * 2 ** i for i in range(L + 1)]
    assert len(ch) == L + 1 and len(dec) == L
    P = M = 0.0
    hw = H * W

    def conv(cin, cout, k, groups=1, scale=1.0, mult=1.0):
        nonlocal P, M
        P += cin * cout * k * k / groups + cout
        M += (cin * cout * k * k / groups) * hw * scale * mult

    def block(c, scale):
        nonlocal P
        dw, ffn = c * dw_exp, c * ffn_exp
        conv(c, dw, 1, scale=scale)
        conv(dw, dw, 3, groups=dw, scale=scale)
        if sca:
            P += (dw / 2) ** 2 + dw / 2
        conv(dw / 2, c, 1, scale=scale)
        conv(c, ffn, 1, scale=scale)
        conv(ffn / 2, c, 1, scale=scale)
        P += 2 * c                                   # beta, gamma
        if norm == 'ln':
            P += 4 * c                               # 两个 LayerNorm2d

    s = 1.0
    conv(in_ch, ch[0], 3, scale=s)
    for i, n in enumerate(enc):
        for _ in range(n):
            block(ch[i], s)
        conv(ch[i], ch[i + 1], 2, scale=s / 4)       # 2x2 步长 2 下采样:按输出像素数计
        s /= 4
    for _ in range(mid):
        block(ch[-1], s)
    for j, n in zip(range(L - 1, -1, -1), dec):
        conv(ch[j + 1], ch[j], 2, scale=s, mult=4.0 if tconv_x4 else 1.0)   # 转置卷积:按输入像素数计
        s *= 4
        for _ in range(n):
            block(ch[j], s)
    conv(ch[0], out_ch, 3, scale=s)
    return P, M


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--search', action='store_true')
    A = ap.parse_args()
    if not A.search:
        P, M = count()
        P4, M4 = count(tconv_x4=True)
        print(f'tiny  预设(图 16): params={P/1e6:.4f}M  MACs={M/1e9:.2f}G(转置卷积 x4 口径 {M4/1e9:.2f}G)  (报告: 0.19M / 10.98G)')
        P, M = count(32, (1, 1, 1, 2), 1, (2, 1, 1, 1), 2, 2, channels=None)
        print(f'small 预设(图 15): params={P/1e6:.4f}M  MACs={M/1e9:.2f}G   (报告: 4.97M / 23.79G)')
    else:
        T_P, T_M = 0.19e6, 10.98e9
        res = []
        for w, e0, e1, e2, mid, d0, d1, d2, dwe, ffe, sca in itertools.product(
                (8, 12, 16, 20, 24), (1, 2, 3, 4), (1, 2, 4), (2, 4, 8), (1, 2, 4, 6), (1, 2), (1, 2), (1, 2), (1, 2), (1, 2), (True,)):
            P, M = count(w, (e0, e1, e2), mid, (d0, d1, d2), dwe, ffe, sca, channels=None)
            err = abs(P - T_P) / T_P + abs(M - T_M) / T_M
            res.append((err, P, M, w, (e0, e1, e2), mid, (d0, d1, d2), dwe, ffe))
        res.sort(key=lambda r: r[0])
        for r in res[:12]:
            print(f'err={r[0]:.3f} params={r[1]/1e6:.3f}M MAC={r[2]/1e9:.2f}G width={r[3]} enc={r[4]} mid={r[5]} dec={r[6]} dw_exp={r[7]} ffn_exp={r[8]}')
