"""RGGB RAW 合成噪声数据集(泊松-高斯 + GAT + int8 输入网格)。
文件名以 _dataset.py 结尾,会被 NAFNet 的 data/__init__.py 自动导入。
train_raw.py 直接使用本类,不依赖 BasicSR 的 yaml 数据流水线。"""
import glob
import numpy as np
import torch

try:
    from ..utils.raw_utils import GAT, sample_ab, aug_packed, quant_in, SIGMA_REF
except ImportError:
    from raw_utils import GAT, sample_ab, aug_packed, quant_in, SIGMA_REF


class RawSynthDataset(torch.utils.data.Dataset):
    """文件为 uint16 的 npy,形状 [4,h,w](packed RGGB,已 BLC 并按 65535 归一化的干净图)。
    返回: net_in[5,s,s], g_in[4,s,s], g_gt[4,s,s], sigma, (a,b), clean[4,s,s]"""

    def __init__(self, pattern, table, patch=128, length=10 ** 6, fixed=False):
        self.files, self.table = sorted(glob.glob(pattern)), table
        assert self.files, f'没有找到数据: {pattern}'
        self.patch, self.length, self.fixed = patch, length, fixed

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        rng = np.random.default_rng(i if self.fixed else None)
        p = np.load(self.files[rng.integers(len(self.files))], mmap_mode='r')   # uint16 [4,h,w]
        _, h, w = p.shape
        s = self.patch
        e = s + 1                                  # 多取 1 个 packed 像素,给增广裁剪留余量
        y, x = rng.integers(h - e + 1), rng.integers(w - e + 1)
        clean = np.asarray(p[:, y:y + e, x:x + e], np.float32) / 65535.0
        if not self.fixed:
            clean = aug_packed(clean, rng)
        clean = np.ascontiguousarray(clean[:, :s, :s])
        a, b = sample_ab(self.table, rng)
        # 泊松-高斯。不对 noisy 做 clip:保留负值,部署时同样不 clip。
        noisy = a * rng.poisson(clean.astype(np.float64) / a) + rng.normal(0, np.sqrt(b), clean.shape)
        gat = GAT(a, b)
        g_in = gat.fwd(noisy).astype(np.float32)
        g_gt = gat.fwd(clean.astype(np.float64)).astype(np.float32)
        sig = np.full((1, s, s), min(gat.sigma / SIGMA_REF, 1.0), np.float32)
        # 网络输入按部署的 int8 网格量化,噪声水平通道用同一网格
        net_in = np.concatenate([quant_in(g_in), quant_in(sig)]).astype(np.float32)
        return (torch.from_numpy(net_in), torch.from_numpy(g_in), torch.from_numpy(g_gt),
                torch.tensor(gat.sigma, dtype=torch.float32),
                torch.tensor([a, b], dtype=torch.float64), torch.from_numpy(clean))
