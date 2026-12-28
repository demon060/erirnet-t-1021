"""ERIRNet 复现用数据集:直接返回 (noisy, clean) 线性 packed RGGB,无 GAT。
文件名以 _dataset.py 结尾,会被 NAFNet 的 data/__init__.py 自动导入。
报告的训练输入为整块 512x512x4(Table 9);patch=512 且块恰为 512 时,crop_aug 会反射补 1 像素以支持保持相位的增广。"""
import numpy as np
import torch

try:
    from ..utils.raw_utils import crop_aug, crop_pair_aug, load_packed, expand_files
    from ..utils.erir_degrade import make_degrader
except ImportError:
    from raw_utils import crop_aug, crop_pair_aug, load_packed, expand_files
    from erir_degrade import make_degrader


class ErirSynthDataset(torch.utils.data.Dataset):
    """uint16 packed 干净图块 npy + 在线退化。形状 [4,h,w] 或 [h,w,4] 均可(自动识别)。
    pattern: glob(支持 **)或 .txt 列表文件。max_val: 归一化分母,prep_raw.py 输出为 65535,rawir 数据集为 4095。
    degrader: 可调用 (clean, rng, level=None) -> noisy;None 时用默认配置。level 固定时可用于分档验证。"""

    def __init__(self, pattern, patch=512, length=10 ** 6, fixed=False, degrader=None, level=None, max_val=65535.0):
        self.files = expand_files(pattern)
        assert self.files, f'没有找到数据: {pattern}'
        self.patch, self.length, self.fixed, self.level, self.max_val = patch, length, fixed, level, max_val
        self.degrader = degrader or make_degrader({})

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        rng = np.random.default_rng(i if self.fixed else None)
        p = load_packed(self.files[rng.integers(len(self.files))], self.max_val)
        clean = crop_aug(p, self.patch, rng, augment=not self.fixed)
        noisy = self.degrader(clean, rng, level=self.level) if self.level else self.degrader(clean, rng)
        return torch.from_numpy(np.ascontiguousarray(noisy)), torch.from_numpy(clean)


class ErirPairDataset(torch.utils.data.Dataset):
    """真实噪声对 npz(noisy/clean,[4,S,S],线性):sid_prepare.py pairs / sidd_prepare.py 的输出。
    用于第 2 阶段对教师做真实数据微调(报告中教师是逐设备微调的)。"""

    def __init__(self, pattern, patch=512, length=10 ** 6, fixed=False):
        self.files = expand_files(pattern)
        assert self.files, f'没有找到数据: {pattern}'
        self.patch, self.length, self.fixed = patch, length, fixed

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        rng = np.random.default_rng(i if self.fixed else None)
        d = np.load(self.files[rng.integers(len(self.files))])
        s = min(self.patch, d['clean'].shape[1], d['clean'].shape[2])
        noisy, clean = crop_pair_aug(d['noisy'], d['clean'], s, rng, augment=not self.fixed)
        return torch.from_numpy(noisy), torch.from_numpy(clean)


class ErirMixDataset(torch.utils.data.Dataset):
    def __init__(self, synth, pair, p_pair=0.5):
        self.synth, self.pair, self.p = synth, pair, p_pair
        self.files = synth.files

    def __len__(self):
        return len(self.synth)

    def __getitem__(self, i):
        return (self.pair if np.random.random() < self.p else self.synth)[i]
