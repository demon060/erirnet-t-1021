"""用合成"短/长曝光对"验证 sid_prepare 的亮度比拟合与噪声参数估计(只需 numpy)。"""
import numpy as np
import _common  # noqa
from sid_prepare import fit_scale, estimate_ab
from raw_utils import GAT, make_net_sample

rng = np.random.default_rng(0)
H = W = 512
yy, xx = np.mgrid[:H, :W]
xl = np.clip(0.35 + 0.3 * np.sin(xx / 37) * np.cos(yy / 53) + 0.1 * rng.standard_normal((H, W)) * 0, 0.02, 0.95)
s_true, a_s, b_s = 0.02, 2e-4, 1e-6                    # 短曝光:亮度比 1/50
xs = a_s * rng.poisson(s_true * xl / a_s) + rng.normal(0, np.sqrt(b_s), xl.shape)
s, corr = fit_scale(xs, xl)
print(f'亮度比 s: 估计 {s:.5f} / 真值 {s_true},相关 {corr:.3f}')
assert abs(s - s_true) / s_true < 0.02
a_true, b_true = a_s / s_true, b_s / s_true ** 2     # 放大域的真值
a, b, r2 = estimate_ab((xs / s).ravel(), xl.ravel())
print(f'放大域 a: {a:.4f}/{a_true:.4f}  b: {b:.3e}/{b_true:.3e}  R2={r2:.3f}  σ_g={GAT(a_true, b_true).sigma:.3f}')
assert abs(a - a_true) / a_true < 0.1 and abs(b - b_true) / b_true < 0.1
smp = make_net_sample(np.stack([xs / s] * 4)[:, :64, :64], np.stack([xl] * 4)[:, :64, :64], a, b)
assert smp[0].shape == (5, 64, 64)
print('test_sid_logic OK')
