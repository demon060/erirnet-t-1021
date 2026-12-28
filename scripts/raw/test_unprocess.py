"""反处理的单元测试(numpy):值域、Bayer 相位、前向还原。"""
import numpy as np
import _common  # noqa
from unprocess_srgb import unprocess, forward_flat
from raw_utils import pack_rggb

rng = np.random.default_rng(0)
n_ok = n_skip = 0
# 1) 平坦彩色图:四个相位的值与理论一致,前向 ISP 能还原
for _ in range(50):
    col = rng.uniform(0.15, 0.85, 3)
    img = np.broadcast_to(col, (16, 16, 3)).astype(np.float32)
    raw, meta = unprocess(img, rng, exposure=0.5)
    p = pack_rggb(raw)
    assert 0 <= raw.min() and raw.max() <= 1
    if min(p[0, 0, 0], p[1, 0, 0], p[3, 0, 0]) <= 0:      # 饱和色经随机 CCM 后出现负值,按设计被钳到 0,不参与还原测试
        n_skip += 1
        continue
    n_ok += 1
    assert np.allclose(p[1], p[2])                                  # 平坦图:两个 G 相同
    rec = forward_flat(np.array([p[0, 0, 0], p[1, 0, 0], p[3, 0, 0]], np.float64), meta)
    assert np.abs(rec - col).max() < 1e-4, (rec, col)
print(f'还原测试: 通过 {n_ok} 个,因负值钳位跳过 {n_skip} 个')
assert n_ok > 20
# 2) Bayer 相位:纯红图,R 相位应明显高于 B 相位
img = np.zeros((16, 16, 3), np.float32); img[..., 0] = 0.8
raw, _ = unprocess(img, rng, 1.0); p = pack_rggb(raw)
assert p[0].mean() > 5 * p[3].mean(), '纯红图的 R 相位应远高于 B 相位'
# 3) 随机图的值域
raw, _ = unprocess(rng.uniform(0, 1, (64, 64, 3)).astype(np.float32), rng, 1.0)
assert raw.shape == (64, 64) and raw.min() >= 0 and raw.max() <= 1
print('test_unprocess OK')
