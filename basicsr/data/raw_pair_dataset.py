"""真实噪声对数据集(如 sid_prepare.py pairs 的输出)+ 与合成数据混合。
npz 内容: noisy[4,S,S](放大域线性值,保留负值), clean[4,S,S], ab=[a,b](放大域噪声参数)。"""
import glob
import numpy as np
import torch

try:
    from ..utils.raw_utils import aug_packed, make_net_sample
except ImportError:
    from raw_utils import aug_packed, make_net_sample


class RawPairDataset(torch.utils.data.Dataset):
    def __init__(self, pattern, patch=128, length=10 ** 6, fixed=False):
        self.files = sorted(glob.glob(pattern))
        assert self.files, f'没有找到数据: {pattern}'
        self.patch, self.length, self.fixed = patch, length, fixed

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        rng = np.random.default_rng(i if self.fixed else None)
        d = np.load(self.files[rng.integers(len(self.files))])
        noisy, clean, (a, b) = d['noisy'], d['clean'], d['ab']
        _, h, w = clean.shape
        s = self.patch
        e = s + 1
        y, x = rng.integers(h - e + 1), rng.integers(w - e + 1)
        noisy, clean = noisy[:, y:y + e, x:x + e], clean[:, y:y + e, x:x + e]
        if not self.fixed:
            seed = int(rng.integers(2 ** 31))              # noisy 与 clean 必须做同样的增广
            noisy = aug_packed(noisy, np.random.default_rng(seed))
            clean = aug_packed(clean, np.random.default_rng(seed))
        noisy, clean = np.ascontiguousarray(noisy[:, :s, :s]), np.ascontiguousarray(clean[:, :s, :s])
        return tuple(torch.from_numpy(np.asarray(v)) for v in make_net_sample(noisy, clean, float(a), float(b)))


class MixDataset(torch.utils.data.Dataset):
    """以概率 p_pair 取真实对,否则取合成样本。"""

    def __init__(self, synth, pair, p_pair=0.5):
        self.synth, self.pair, self.p = synth, pair, p_pair

    def __len__(self):
        return len(self.synth)

    def __getitem__(self, i):
        use_pair = np.random.random() < self.p
        return (self.pair if use_pair else self.synth)[i]
