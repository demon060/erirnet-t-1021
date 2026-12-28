"""RGGB RAW 去噪公共工具:pack/unpack、GAT、噪声表采样、保持 Bayer 相位的增广、int8 输入网格。
只依赖 numpy。训练、评估、导出、C 对拍共用,保证口径一致。
"""
import numpy as np

SIGMA_REF = 0.1          # 噪声水平通道的归一化参考
IN_SCALE = 160.0         # 输入 int8 网格:q_u = clip(round(g*160), -48, 207);int8 = q_u - 80
IN_ZP = -80
RES_STEP = 1.0 / 16.0    # 残差输出网格:int8 * (1/16),范围 [-8, 7.9375] σ


def pack_rggb(raw):
    """[H,W] -> [4,H/2,W/2],通道序 R,G1,G2,B"""
    return np.stack([raw[0::2, 0::2], raw[0::2, 1::2], raw[1::2, 0::2], raw[1::2, 1::2]])


def unpack_rggb(p):
    _, h, w = p.shape
    out = np.empty((2 * h, 2 * w), p.dtype)
    out[0::2, 0::2], out[0::2, 1::2], out[1::2, 0::2], out[1::2, 1::2] = p
    return out


def quant_in(g):
    """模拟部署时的 int8 输入网格(返回浮点值,即 (int8-ZP)/160)"""
    return np.clip(np.round(g * IN_SCALE), -48, 207) / IN_SCALE


def quant_in_int8(g):
    """与 C 的 lut_q 一致的 int8 值"""
    return (np.clip(np.round(g * IN_SCALE), -48, 207) + IN_ZP).astype(np.int8)


class GAT:
    """广义 Anscombe 变换,噪声模型 var = a*x + b(x 为 BLC 后归一化到 [0,1] 的线性值)。
    归一化使 g(0)=0, g(1)=1,变换域噪声标准差 sigma = 1/scale。
    注意:sqrt 参数 <=0 的像素(x < -(3a/8 + b/a))会被钳位,这是 GAT 的固有限制;
    训练与部署用同一公式,所以口径一致。"""

    def __init__(self, a, b):
        self.a, self.b = float(a), float(b)
        self.f0, self.f1 = self._f(0.0), self._f(1.0)
        self.scale = self.f1 - self.f0
        self.sigma = 1.0 / self.scale

    def _f(self, x):
        return 2 / self.a * np.sqrt(np.maximum(self.a * x + 3 / 8 * self.a ** 2 + self.b, 1e-12))

    def fwd(self, x):
        return (self._f(x) - self.f0) / self.scale

    def inv(self, g):
        f = g * self.scale + self.f0
        return ((self.a * f / 2) ** 2 - 3 / 8 * self.a ** 2 - self.b) / self.a


def sample_ab(table, rng):
    """在标定表任意两档之间对数插值,覆盖连续增益范围。table: [[a,b],...]"""
    i, j, t = rng.integers(len(table)), rng.integers(len(table)), rng.random()
    la = (1 - t) * np.log(table[i][0]) + t * np.log(table[j][0])
    lb = (1 - t) * np.log(table[i][1]) + t * np.log(table[j][1])
    return float(np.exp(la)), float(np.exp(lb))


def interp_ab(table_gain, table_ab, gain):
    """部署侧:按模拟增益在标定表中对 log(a)、log(b) 线性插值。
    table_gain: 升序增益列表;table_ab: 对应 [[a,b],...]"""
    g = np.asarray(table_gain, np.float64)
    ab = np.log(np.asarray(table_ab, np.float64))
    gain = float(np.clip(gain, g[0], g[-1]))
    return float(np.exp(np.interp(gain, g, ab[:, 0]))), float(np.exp(np.interp(gain, g, ab[:, 1])))


def aug_packed(p, rng):
    """保持 RGGB 相位的增广。p: [4,h,w] (R,G1,G2,B),返回 [4,h',w'],h'、w' 可能比输入小 1。

    做法:还原成整幅 RAW -> 翻转/转置 -> 翻转后裁掉首尾各 1 行/列(使 R 仍在偶数行偶数列)
    -> 重新 pack。注意:不能用"packed 域翻转 + 通道互换",那样会让 R 通道装进绿色像素。
    转置不改变 RGGB 排布(只是 G1/G2 互换),无需裁剪。
    调用者应多取 1 个 packed 像素,增广后再裁成目标大小。"""
    raw = unpack_rggb(p)
    if rng.random() < .5:
        raw = raw[:, ::-1][:, 1:-1]
    if rng.random() < .5:
        raw = raw[::-1, :][1:-1, :]
    if rng.random() < .5:
        raw = raw.T
    return np.ascontiguousarray(pack_rggb(np.ascontiguousarray(raw)))


def make_net_sample(noisy, clean, a, b):
    """由线性域 noisy/clean([4,s,s],已 BLC+归一化,noisy 保留负值)构造训练样本(numpy)。
    返回 (net_in[5,s,s], g_in[4,s,s], g_gt[4,s,s], sigma, [a,b], clean),与合成数据集同口径。"""
    gat = GAT(a, b)
    g_in = gat.fwd(noisy.astype(np.float64)).astype(np.float32)
    g_gt = gat.fwd(clean.astype(np.float64)).astype(np.float32)
    s = noisy.shape[-1]
    sig = np.full((1,) + noisy.shape[1:], min(gat.sigma / SIGMA_REF, 1.0), np.float32)
    net_in = np.concatenate([quant_in(g_in), quant_in(sig)]).astype(np.float32)
    return net_in, g_in, g_gt, np.float32(gat.sigma), np.array([a, b], np.float64), clean.astype(np.float32)


def _pad_to(p, e):
    """把 packed 块 [C,h,w] 反射补到至少 e x e(用于块边长恰好等于 patch 的情形)。"""
    _, h, w = p.shape
    if h >= e and w >= e:
        return p
    return np.pad(np.asarray(p, np.float32), ((0, 0), (0, max(0, e - h)), (0, max(0, e - w))), mode='reflect')


def crop_aug(p, s, rng, augment=True):
    """从 packed 块 p[4,h,w] 随机裁 s x s,并(可选)做保持 RGGB 相位的增广。返回 float32 [4,s,s]。
    增广会让尺寸缩小 1 个 packed 像素,所以先多取 1 个;块恰好等于 s 时反射补 1 像素(训练 512 块、patch 512 的情形)。"""
    assert p.shape[1] >= s and p.shape[2] >= s, '块比 patch 小'
    e = s + 1
    p = _pad_to(p, e)
    _, h, w = p.shape
    y, x = rng.integers(h - e + 1), rng.integers(w - e + 1)
    c = np.asarray(p[:, y:y + e, x:x + e], np.float32)
    if augment:
        c = aug_packed(c, rng)
    return np.ascontiguousarray(c[:, :s, :s])


def crop_pair_aug(a, b, s, rng, augment=True):
    """成对裁剪:a、b 取同一位置、做同一增广(用于 noisy/clean 真实对)。"""
    assert a.shape == b.shape and a.shape[1] >= s and a.shape[2] >= s
    e = s + 1
    a, b = _pad_to(a, e), _pad_to(b, e)
    _, h, w = a.shape
    y, x = rng.integers(h - e + 1), rng.integers(w - e + 1)
    ca, cb = np.asarray(a[:, y:y + e, x:x + e], np.float32), np.asarray(b[:, y:y + e, x:x + e], np.float32)
    if augment:
        seed = int(rng.integers(2 ** 31))
        ca = aug_packed(ca, np.random.default_rng(seed))
        cb = aug_packed(cb, np.random.default_rng(seed))
    return np.ascontiguousarray(ca[:, :s, :s]), np.ascontiguousarray(cb[:, :s, :s])


def to_chw(a):
    """把 packed 块统一成 [4,h,w]。接受 [4,h,w] 或 [h,w,4](rawir 数据集卡片写的是 512x512x4,即通道在最后)。"""
    a = np.asarray(a)
    if a.ndim == 3 and a.shape[0] == 4 and a.shape[2] != 4:
        return a
    if a.ndim == 3 and a.shape[2] == 4:
        return np.ascontiguousarray(a.transpose(2, 0, 1))
    if a.ndim == 3 and a.shape[0] == 4:
        return a
    raise ValueError(f'无法识别的 packed 形状 {a.shape}')


def load_packed(path, max_val=65535.0):
    """读取 packed RGGB 块 -> float32 [4,h,w],值域 /max_val 归一化。
    max_val: prep_raw.py 输出为 65535;rawir 数据集为 4095(2**12-1)。"""
    return (to_chw(np.load(path)).astype(np.float32) / float(max_val))


def expand_files(pattern):
    """pattern 可以是 glob(支持 **)或 .txt 列表文件(每行一个路径,# 开头为注释)。"""
    import glob as _glob
    if isinstance(pattern, (list, tuple)):
        return sorted(pattern)
    if str(pattern).endswith('.txt'):
        return [ln.strip() for ln in open(pattern) if ln.strip() and not ln.startswith('#')]
    return sorted(_glob.glob(pattern, recursive=True))
