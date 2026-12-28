"""分块推理的 numpy 参考实现(与 C 代码逐步对应)。不依赖 torch:
net_fn 是任意 callable: ndarray[1,5,T,T] -> ndarray[1,4,T,T](残差,单位 σ)。"""
import numpy as np

try:
    from .raw_utils import GAT, pack_rggb, unpack_rggb, quant_in, SIGMA_REF
except ImportError:
    from raw_utils import GAT, pack_rggb, unpack_rggb, quant_in, SIGMA_REF


def tile_input(gp, sig_val, y, x, T):
    """从已补边的 g 图(gp:[4,Hp,Wp])中取 (y,x) 起、边长 T 的 tile,拼噪声水平通道,按 int8 网格量化。"""
    g = gp[:, y:y + T, x:x + T]
    sig = np.full((1, T, T), sig_val, np.float32)
    return np.concatenate([quant_in(g), quant_in(sig)]).astype(np.float32)


def denoise_raw(net_fn, raw, a, b, core=48, halo=16, quant_out=True):
    """raw: [H,W] float,已 BLC+归一化(保留负值),RGGB,H/W 为偶数。core/halo 单位 packed 像素,须为 4 的倍数。
    返回去噪后的 [H,W](线性域,已 clip 到 [0,1])。"""
    assert core % 4 == 0 and halo % 4 == 0
    gat = GAT(a, b)
    g = gat.fwd(pack_rggb(raw)).astype(np.float32)               # [4,h,w]
    _, h, w = g.shape
    ph, pw = (-h) % core, (-w) % core
    # 在 packed 域 reflect 补边,不破坏 Bayer 相位;C 的 reflect() 与此一致
    gp = np.pad(g, ((0, 0), (halo, halo + ph), (halo, halo + pw)), mode='reflect')
    sig_val = min(gat.sigma / SIGMA_REF, 1.0)
    T = core + 2 * halo
    out = np.zeros((4, h + ph, w + pw), np.float32)
    for y in range(0, h + ph, core):
        for x in range(0, w + pw, core):
            r = net_fn(tile_input(gp, sig_val, y, x, T)[None])[0][:, halo:halo + core, halo:halo + core]
            if quant_out:                                         # 模拟 int8 残差输出
                r = np.clip(np.round(r * 16) / 16, -8, 127 / 16)
            out[:, y:y + core, x:x + core] = gp[:, y + halo:y + halo + core, x + halo:x + halo + core] + gat.sigma * r
    return unpack_rggb(np.clip(gat.inv(out[:, :h, :w]), 0, 1).astype(np.float32))


def tile_vs_whole(net_fn, raw, a, b, core=48, halo=16):
    """tile 推理 与 "单块整图推理" 的最大差(线性域,浮点输出)。用来判断 halo 是否够用。"""
    h = raw.shape[0] // 2
    big = ((h + 3) // 4) * 4
    big = max(big, core)
    r_tile = denoise_raw(net_fn, raw, a, b, core, halo, quant_out=False)
    r_whole = denoise_raw(net_fn, raw, a, b, big, halo, quant_out=False)
    return float(np.abs(r_tile - r_whole).max())
