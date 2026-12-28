"""NAFNet-Tiny 公共模块(去掉 SCA 的 NAFBlock,可分块、可量化)+ RGB 版整网(可选)。
放在 basicsr/models/archs/ 下,会被 NAFNet 的 archs/__init__.py 自动导入。"""
import torch
import torch.nn as nn


def make_norm(kind, c):
    return nn.BatchNorm2d(c) if kind == 'bn' else nn.Identity()


class SimpleGate(nn.Module):
    def forward(self, x):
        a, b = x.chunk(2, dim=1)
        return a * b


class NAFBlockMCU(nn.Module):
    """去掉 SCA 的 NAFBlock。norm='none' 时无归一化(β/γ 零初始化保证起步稳定)。"""

    def __init__(self, c, dw_expand=2, ffn_expand=2, norm='none'):
        super().__init__()
        dw, ffn = c * dw_expand, c * ffn_expand
        self.norm1, self.norm2 = make_norm(norm, c), make_norm(norm, c)
        self.conv1 = nn.Conv2d(c, dw, 1)
        self.conv2 = nn.Conv2d(dw, dw, 3, padding=1, groups=dw)
        self.conv3 = nn.Conv2d(dw // 2, c, 1)
        self.conv4 = nn.Conv2d(c, ffn, 1)
        self.conv5 = nn.Conv2d(ffn // 2, c, 1)
        self.sg = SimpleGate()
        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, x):
        y = self.sg(self.conv2(self.conv1(self.norm1(x))))
        x = x + self.conv3(y) * self.beta
        y = self.sg(self.conv4(self.norm2(x)))
        return x + self.conv5(y) * self.gamma


@torch.no_grad()
def fold_beta_gamma(model):
    """导出前把 β/γ 折叠进 conv3/conv5。只能折叠一次(折叠后 β=γ=1,重复调用无副作用)。"""
    for m in model.modules():
        if isinstance(m, NAFBlockMCU):
            for conv, s in ((m.conv3, m.beta), (m.conv5, m.gamma)):
                conv.weight.mul_(s.view(-1, 1, 1, 1))
                conv.bias.mul_(s.view(-1))
            m.beta.fill_(1)
            m.gamma.fill_(1)


class NAFNetTiny(nn.Module):
    """RGB 版(非 RAW 输入时使用)。"""

    def __init__(self, img_channel=3, width=16, enc_blk_nums=(1, 1), middle_blk_num=2,
                 dec_blk_nums=(1, 1), unshuffle=2, norm='none'):
        super().__init__()
        self.pad_mult = unshuffle * 2 ** len(enc_blk_nums)
        self.unshuffle = nn.PixelUnshuffle(unshuffle)
        self.shuffle = nn.PixelShuffle(unshuffle)
        cin = img_channel * unshuffle ** 2
        self.intro = nn.Conv2d(cin, width, 3, padding=1)
        self.ending = nn.Conv2d(width, cin, 3, padding=1)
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

    def forward(self, inp):
        x = self.intro(self.unshuffle(inp))
        skips = []
        for enc, down in zip(self.encoders, self.downs):
            x = enc(x)
            skips.append(x)
            x = down(x)
        x = self.middle(x)
        for dec, up, s in zip(self.decoders, self.ups, reversed(skips)):
            x = dec(up(x) + s)
        return self.shuffle(self.ending(x)) + inp
