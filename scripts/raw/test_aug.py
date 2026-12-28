"""单元测试(只需 numpy):增广必须保持 RGGB 相位;GAT 往返;pack/unpack 往返。"""
import numpy as np
import _common  # noqa
from raw_utils import *


def main():
    H = W = 64
    r, c = np.mgrid[:H, :W]
    code = np.where((r % 2 == 0) & (c % 2 == 0), 0, np.where((r % 2 == 1) & (c % 2 == 1), 3, 1))
    raw = (code * 1000 + (r * W + c) % 7).astype(np.float32)   # 像素值里带颜色码
    p = pack_rggb(raw)
    assert np.array_equal(unpack_rggb(p), raw)
    rng = np.random.default_rng(0)
    for _ in range(300):
        q = aug_packed(p, rng)
        for k, e in enumerate([0, 1, 1, 3]):
            assert (np.floor(q[k] / 1000) == e).all(), '增广破坏了 Bayer 相位'
    g = GAT(0.004, 4e-5)
    x = np.linspace(0, 1, 1001)
    assert np.abs(g.inv(g.fwd(x)) - x).max() < 1e-9
    assert abs(g.fwd(0.0)) < 1e-12 and abs(g.fwd(1.0) - 1) < 1e-12
    print('test_aug OK')


if __name__ == '__main__':
    main()
