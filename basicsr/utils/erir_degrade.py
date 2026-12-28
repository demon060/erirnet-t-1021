"""RAW 去噪+去模糊的在线退化管线(仅 numpy),按 NTIRE 2025 RAW Image Restoration 挑战报告的三档退化设置:
  level 1: y = x + n               只有噪声
  level 2: y = (x*k) + n           噪声和/或模糊,模糊概率 0.3;报告还写了"0.5 of real noise",含义不明。
                                   这里把噪声视为总是存在(报告 Table 2 中 level 2 的输入 PSNR 低于 level 1,
                                   若有三成以上图像完全无退化,这个数不会更低);想按字面理解(噪声概率 0.5)可传 level_probs={2: (0.3, 0.5)}
  level 3: y = (x*k) + n           所有图像都有模糊和噪声
报告中的 BSRAW/AISP 管线("real noise profiles"、多种 PSF)是官方实现;本文件是我自己写的简化版,不是官方代码。
想用官方管线:在配置里写 degrade.external = "模块:函数",函数签名 f(clean[4,S,S], rng) -> noisy 或 (noisy, info)。

噪声模型三选一(degrade.noise):
  brooks : a 对数均匀,b 与 a 按 b=exp(2.18 ln a + 1.2 + N(0,0.26)) 耦合(Brooks et al. 2019,来自我的记忆,请核对)
  hetero : 异方差高斯 var = s1^2 * x + s2^2。s1、s2 的取值范围(5e-3~5e-2、1e-3~1e-2)取自报告中 Miers 队对基线设置的描述;
           "var = s1^2*x + s2^2" 这个公式是我的假设(报告没写公式),与上述范围的量级一致。
  table  : 从标定表 [[a,b],...] 里按对数插值采样(例如 calib_noise.py 的结果或 DNG NoiseProfile)
输入输出均为 packed RGGB 线性值 [4,S,S],BLC 已扣除并归一化到 [0,1]。"""
import importlib
import json
import numpy as np

LEVELS = {1: (0.0, 1.0), 2: (0.3, 1.0), 3: (1.0, 1.0)}          # level -> (p_blur, p_noise)


def sample_noise_params(rng, shot_range=(1e-4, 1.2e-2)):
    a = float(np.exp(rng.uniform(np.log(shot_range[0]), np.log(shot_range[1]))))
    b = float(np.exp(2.18 * np.log(a) + 1.2 + rng.normal(0, 0.26)))
    return a, b


def sample_hetero_params(rng, sigma1=(5e-3, 5e-2), sigma2=(1e-3, 1e-2)):
    s1 = np.exp(rng.uniform(np.log(sigma1[0]), np.log(sigma1[1])))
    s2 = np.exp(rng.uniform(np.log(sigma2[0]), np.log(sigma2[1])))
    return float(s1 ** 2), float(s2 ** 2)


def sample_table_params(rng, table):
    i, j, t = rng.integers(len(table)), rng.integers(len(table)), rng.random()
    la = (1 - t) * np.log(table[i][0]) + t * np.log(table[j][0])
    lb = (1 - t) * np.log(table[i][1]) + t * np.log(table[j][1])
    return float(np.exp(la)), float(np.exp(lb))


def random_blur_kernel(rng, sigma_range=(0.2, 2.5)):
    """随机旋转的各向异性高斯核,和为 1。尺寸 = 2*ceil(3*sigma_max)+1。"""
    s1, s2 = rng.uniform(*sigma_range, size=2)
    th = rng.uniform(0, np.pi)
    r = int(np.ceil(3 * max(s1, s2)))
    y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float64)
    xr, yr = x * np.cos(th) + y * np.sin(th), -x * np.sin(th) + y * np.cos(th)
    k = np.exp(-0.5 * ((xr / s1) ** 2 + (yr / s2) ** 2))
    return k / k.sum()


def blur(x, k):
    """x: [C,H,W];k: [K,K](奇数边长)。反射补边 + FFT 卷积,边界处无环绕伪影。"""
    K = k.shape[0]
    r = K // 2
    xp = np.pad(x, ((0, 0), (r, r), (r, r)), mode='reflect')
    Hp, Wp = xp.shape[-2:]
    kp = np.zeros((Hp, Wp))
    kp[:K, :K] = k
    kp = np.roll(kp, (-r, -r), axis=(0, 1))                     # 核中心移到原点
    y = np.fft.irfft2(np.fft.rfft2(xp, axes=(-2, -1)) * np.fft.rfft2(kp), s=(Hp, Wp), axes=(-2, -1))
    return y[:, r:r + x.shape[1], r:r + x.shape[2]].astype(x.dtype)


def add_noise(x, a, b, rng):
    """泊松-高斯:a*Poisson(x/a) + N(0, b)。x >= 0。"""
    x = np.maximum(x, 0).astype(np.float64)
    return (a * rng.poisson(x / a) + rng.normal(0, np.sqrt(b), x.shape)).astype(np.float32)


def add_noise_hetero(x, a, b, rng):
    """异方差高斯:x + N(0, a*x + b)。"""
    x = x.astype(np.float64)
    return (x + rng.normal(0, 1, x.shape) * np.sqrt(np.maximum(a * x + b, 0))).astype(np.float32)


class Degrader:
    """可调用对象:degrader(clean, rng, level=None) -> noisy。level=None 时在配置的 levels 中均匀采样。"""

    def __init__(self, levels=(1, 2, 3), noise='brooks', table=None, shot_range=(1e-4, 1.2e-2),
                 sigma1=(5e-3, 5e-2), sigma2=(1e-3, 1e-2), clip=False, blur_sigma=(0.2, 2.5), level_probs=None):
        self.levels, self.noise, self.clip = list(levels), noise, clip
        self.probs = dict(LEVELS)
        for k, v in (level_probs or {}).items():
            self.probs[int(k)] = tuple(v)
        self.shot_range, self.sigma1, self.sigma2, self.blur_sigma = shot_range, sigma1, sigma2, blur_sigma
        if noise == 'table':
            if isinstance(table, str):
                t = json.load(open(table))
                table = [[e['a'], e['b']] for e in t['gains']] if isinstance(t, dict) else t
            assert table, "noise='table' 需要 table(列表或 JSON 路径)"
        self.table = table
        assert noise in ('brooks', 'hetero', 'table')

    def sample(self, rng):
        if self.noise == 'hetero':
            return sample_hetero_params(rng, self.sigma1, self.sigma2)
        if self.noise == 'table':
            return sample_table_params(rng, self.table)
        return sample_noise_params(rng, self.shot_range)

    def __call__(self, clean, rng, level=None, return_info=False):
        """每个样本固定先抽两个均匀数和两个独立随机流(模糊用一个、噪声用一个),与档位无关。
        因此同一个种子下:level 2 被模糊的样本一定也在 level 3 被模糊,且模糊核、噪声参数和噪声实现完全相同,
        三档之间只有"是否模糊/是否加噪"的差别,评估时三档的难度顺序才是可信的(此前每档各自抽噪声参数,
        档位之间的差异会被噪声参数的随机波动淹没)。"""
        level = int(rng.choice(self.levels)) if level is None else level
        p_blur, p_noise = self.probs[level]
        u_blur, u_noise = rng.random(), rng.random()
        blur_rng = np.random.default_rng(int(rng.integers(2 ** 62)))
        noise_rng = np.random.default_rng(int(rng.integers(2 ** 62)))
        x, info = clean, {'level': level, 'blur': False, 'noise': False}
        if u_blur < p_blur:
            x = blur(x, random_blur_kernel(blur_rng, self.blur_sigma))
            info['blur'] = True
        if u_noise < p_noise:                                     # 先模糊再加噪(噪声来自传感器,在光学模糊之后)
            a, b = self.sample(noise_rng)
            x = add_noise_hetero(x, a, b, noise_rng) if self.noise == 'hetero' else add_noise(x, a, b, noise_rng)
            info.update(noise=True, ab=(a, b))
        x = np.clip(x, 0, 1).astype(np.float32) if self.clip else np.asarray(x, np.float32)
        return (x, info) if return_info else x


def make_degrader(cfg=None):
    """cfg 为 yml 里的 data.degrade 字典。external 存在时返回包装后的外部函数(忽略其余键)。"""
    cfg = dict(cfg or {})
    ext = cfg.pop('external', None)
    if ext:
        mod, fn = ext.split(':')
        f = getattr(importlib.import_module(mod), fn)

        def wrapped(clean, rng, level=None, return_info=False):
            out = f(clean, rng)
            noisy, info = out if isinstance(out, tuple) else (out, {})
            return (np.asarray(noisy, np.float32), info) if return_info else np.asarray(noisy, np.float32)
        return wrapped
    return Degrader(**cfg)


def degrade(clean, rng, p_blur=0.5, shot_range=(1e-4, 1.2e-2), clip=False):
    """旧接口(保持兼容):按给定模糊概率先模糊再加噪。返回 (noisy, info)。"""
    x, info = clean, {'blur': False}
    if rng.random() < p_blur:
        x = blur(x, random_blur_kernel(rng))
        info['blur'] = True
    a, b = sample_noise_params(rng, shot_range)
    info['ab'] = (a, b)
    noisy = add_noise(x, a, b, rng)
    return (np.clip(noisy, 0, 1) if clip else noisy), info
