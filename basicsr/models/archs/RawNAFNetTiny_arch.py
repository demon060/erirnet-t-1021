"""RGGB RAW 版 NAFNet-Tiny:输入 [B,5,h,w](4 路 GAT 值 + 1 路噪声水平),输出 [B,4,h,w] 残差(单位 σ)。
加回输入、逆 GAT 都在网络外完成(训练脚本 / C 代码)。"""
import torch.nn as nn

try:                                  # 作为 basicsr 包内模块导入
    from .NAFNetTiny_arch import NAFBlockMCU
except ImportError:                   # 脚本里按顶层模块导入
    from NAFNetTiny_arch import NAFBlockMCU


def receptive_field(enc=(1, 1), mid=1, dec=(1, 1)):
    """packed 域理论感受野(像素)。严格等价整图推理需要 halo >= (rf-1)/2,再向上取 4 的倍数。"""
    rf, jump = 1, 1
    rf += 2 * jump                                   # intro 3x3
    for n in enc:
        rf += 2 * jump * n
        rf += 1 * jump
        jump *= 2
    rf += 2 * jump * mid
    for n in dec:
        jump //= 2
        rf += 2 * jump * n
    rf += 2 * jump                                   # ending 3x3
    return rf


class RawNAFNetTiny(nn.Module):
    def __init__(self, in_ch=5, out_ch=4, width=16, enc_blk_nums=(1, 1),
                 middle_blk_num=1, dec_blk_nums=(1, 1), norm='none'):
        super().__init__()
        self.pad_mult = 2 ** len(enc_blk_nums)       # tile 边长必须是它的倍数
        self.intro = nn.Conv2d(in_ch, width, 3, padding=1)
        self.ending = nn.Conv2d(width, out_ch, 3, padding=1)
        self.encoders, self.downs = nn.ModuleList(), nn.ModuleList()
        self.decoders, self.ups = nn.ModuleList(), nn.ModuleList()
        c = width
        for n in enc_blk_nums:
            self.encoders.append(nn.Sequential(*[NAFBlockMCU(c, norm=norm) for _ in range(n)]))
            self.downs.append(nn.Conv2d(c, c * 2, 2, 2))
            c *= 2
        self.middle = nn.Sequential(*[NAFBlockMCU(c, norm=norm) for _ in range(middle_blk_num)])
        for n in dec_blk_nums:
            self.ups.append(nn.Sequential(nn.Conv2d(c, c * 2, 1, bias=False), nn.PixelShuffle(2)))
            c //= 2
            self.decoders.append(nn.Sequential(*[NAFBlockMCU(c, norm=norm) for _ in range(n)]))

    def forward(self, x):
        x = self.intro(x)
        skips = []
        for enc, down in zip(self.encoders, self.downs):
            x = enc(x)
            skips.append(x)
            x = down(x)
        x = self.middle(x)
        for dec, up, s in zip(self.decoders, self.ups, reversed(skips)):
            x = dec(up(x) + s)
        return self.ending(x)
