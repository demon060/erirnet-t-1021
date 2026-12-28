"""ERIRNet-T / ERIRNet-S 的近似重建(非 Samsung 官方实现)。

依据:NTIRE 2025 RAW Image Restoration 挑战报告(arXiv 2506.02197)中 Samsung AI Camera 队的描述,以及报告的图 15、图 16。
  small(ERIRNet-S,图 15):3x3 卷积;通道 32/64/128/256,下采样 4 次到 H/16 的 512C;编码 NafBlock 1/1/1/2,中间 1;
        解码(深->浅)2/1/1/1;升采样为 1x1 卷积 + PixelShuffle;3x3 输出卷积 + 全局残差。
  tiny(ERIRNet-T,图 16):通道 32/48/64/64(不翻倍),3 次 2x2 下采样到 H/8;编码 NafBlock 2/2/2,H/8 处中间 2;
        解码(深->浅)2/1/1;升采样为 2x2 转置卷积;3x3 输出卷积 + 全局残差。
图里没有标出的细节(我的推断,可能与官方不同):
  * NafBlock 的 dw/ffn 扩展比:small 取 2/2(参数量与报告最接近);tiny 取 1/1(报告:ffn 扩展比比 S 更小;
    只有 1/1 能使参数量与报告的 0.19M 吻合);
  * 是否含 SCA:报告文字未提及。S 在不含 SCA 时参数量更接近报告,故默认 sca=False;
  * 是否含 LayerNorm2d:默认保留(norm='ln')。
统计(scripts/raw/erirnet_count.py,512x512x4 输入):
  small: 4.86M / 23.23 GMAC   报告: 4.97M / 23.79 GMac   (参数 -2.2%,MAC -2.4%)
  tiny : 0.188M / 6.98 GMAC   报告: 0.19M / 10.98 GMac   参数吻合;MAC 低于报告,我没能解释这个差距
         (若工具把转置卷积的 MAC 按输出像素数计,则为 8.99 GMAC,仍低于报告)。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _ckpt


class LayerNorm2d(nn.Module):
    def __init__(self, c, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c))
        self.bias = nn.Parameter(torch.zeros(c))
        self.eps = eps

    def forward(self, x):
        # 沿通道维做 LayerNorm。用融合算子 F.layer_norm:反向传播只保存输入和统计量。
        # 此前逐步手写(mean / pow / sqrt / 乘加)会为每次调用保存十来张全分辨率中间张量,显存多出数倍。
        # 数学上相同(有偏方差,eps 在根号内),参数名不变,旧权重可直接加载。
        return F.layer_norm(x.permute(0, 2, 3, 1), (x.shape[1],), self.weight, self.bias, self.eps).permute(0, 3, 1, 2)


class SimpleGate(nn.Module):
    def forward(self, x):
        a, b = x.chunk(2, dim=1)
        return a * b


class NAFBlockE(nn.Module):
    def __init__(self, c, dw_expand=2, ffn_expand=2, sca=True, norm='ln'):
        super().__init__()
        dw, ffn = c * dw_expand, c * ffn_expand
        self.conv1 = nn.Conv2d(c, dw, 1)
        self.conv2 = nn.Conv2d(dw, dw, 3, padding=1, groups=dw)
        self.conv3 = nn.Conv2d(dw // 2, c, 1)
        self.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(dw // 2, dw // 2, 1)) if sca else None
        self.conv4 = nn.Conv2d(c, ffn, 1)
        self.conv5 = nn.Conv2d(ffn // 2, c, 1)
        self.norm1 = LayerNorm2d(c) if norm == 'ln' else nn.Identity()
        self.norm2 = LayerNorm2d(c) if norm == 'ln' else nn.Identity()
        self.sg = SimpleGate()
        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, x):
        y = self.sg(self.conv2(self.conv1(self.norm1(x))))
        if self.sca is not None:
            y = y * self.sca(y)
        x = x + self.conv3(y) * self.beta
        y = self.sg(self.conv4(self.norm2(x)))
        return x + self.conv5(y) * self.gamma


class ERIRNet(nn.Module):
    """U 形 NAFNet。输入/输出 [B,4,h,w](packed RGGB,线性值),输出含全局残差。
    channels:各级通道数(长度 = 级数+1,最后一项为中间层);None 时按 width 逐级翻倍(NAFNet 默认,图 15 的 S)。
    enc_blk_nums 由浅到深;dec_blk_nums 由深到浅(与 NAFNet 官方实现一致)。"""

    def __init__(self, in_ch=4, out_ch=4, width=32, enc_blk_nums=(2, 2, 2), middle_blk_num=2,
                 dec_blk_nums=(2, 1, 1), dw_expand=1, ffn_expand=1, sca=False, norm='ln',
                 up_mode='convtranspose', channels=(32, 48, 64, 64), use_checkpoint=False):
        super().__init__()
        self.use_checkpoint = use_checkpoint        # 训练时对每个 NafBlock 做梯度检查点:显存大幅下降,速度约慢 30%
        L = len(enc_blk_nums)
        assert len(dec_blk_nums) == L
        chs = list(channels) if channels else [width * 2 ** i for i in range(L + 1)]
        assert len(chs) == L + 1
        self.pad_mult = 2 ** L
        mk = lambda c: NAFBlockE(c, dw_expand, ffn_expand, sca, norm)
        self.intro = nn.Conv2d(in_ch, chs[0], 3, padding=1)
        self.ending = nn.Conv2d(chs[0], out_ch, 3, padding=1)
        self.encoders, self.downs = nn.ModuleList(), nn.ModuleList()
        self.decoders, self.ups = nn.ModuleList(), nn.ModuleList()
        for i, n in enumerate(enc_blk_nums):
            self.encoders.append(nn.Sequential(*[mk(chs[i]) for _ in range(n)]))
            self.downs.append(nn.Conv2d(chs[i], chs[i + 1], 2, 2))              # 图 16:down Conv 2x2
        self.middle = nn.Sequential(*[mk(chs[-1]) for _ in range(middle_blk_num)])
        for j, n in zip(range(L - 1, -1, -1), dec_blk_nums):
            if up_mode == 'convtranspose':                                      # 图 16(T):up Conv 2x2
                self.ups.append(nn.ConvTranspose2d(chs[j + 1], chs[j], 2, 2))
            else:                                                               # 图 15(S):1x1 卷积 + PixelShuffle
                self.ups.append(nn.Sequential(nn.Conv2d(chs[j + 1], 4 * chs[j], 1, bias=False), nn.PixelShuffle(2)))
            self.decoders.append(nn.Sequential(*[mk(chs[j]) for _ in range(n)]))

    def _run(self, seq, x):
        for blk in seq:
            if self.use_checkpoint and self.training and torch.is_grad_enabled() and x.requires_grad:
                x = _ckpt(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        return x

    def forward(self, inp):
        _, _, H, W = inp.shape
        ph, pw = (-H) % self.pad_mult, (-W) % self.pad_mult
        x = F.pad(inp, (0, pw, 0, ph), mode='reflect') if (ph or pw) else inp
        f = self.intro(x)
        skips = []
        for enc, down in zip(self.encoders, self.downs):
            f = self._run(enc, f)
            skips.append(f)
            f = down(f)
        f = self._run(self.middle, f)
        for dec, up, s in zip(self.decoders, self.ups, reversed(skips)):
            f = self._run(dec, up(f) + s)
        out = self.ending(f) + x
        return out[:, :, :H, :W]


PRESETS = {
    # 图 15:通道 32/64/128/256/512,编码 1/1/1/2,中间 1,解码(深->浅)2/1/1/1,PixelShuffle 升采样
    'small': dict(width=32, channels=None, enc_blk_nums=(1, 1, 1, 2), middle_blk_num=1, dec_blk_nums=(2, 1, 1, 1),
                  dw_expand=2, ffn_expand=2, sca=False, up_mode='pixelshuffle'),
    # 图 16:通道 32/48/64/64(不翻倍),编码 2/2/2,H/8 处中间 2,解码(深->浅)2/1/1,2x2 转置卷积升采样
    'tiny': dict(width=32, channels=(32, 48, 64, 64), enc_blk_nums=(2, 2, 2), middle_blk_num=2, dec_blk_nums=(2, 1, 1),
                 dw_expand=1, ffn_expand=1, sca=False, up_mode='convtranspose'),
}


def build_erirnet(preset='tiny', **overrides):
    cfg = dict(PRESETS[preset]) if preset else {}
    cfg.update(overrides)
    return ERIRNet(**cfg)
