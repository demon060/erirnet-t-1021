"""用合成"SIDD 风格"MAT 数据验证 sidd_prepare 的逻辑:pattern 识别、NoiseProfile 解析、
噪声参数估计与 DNG 值一致、非 RGGB 排布的裁剪(只需 numpy+scipy)。"""
import os, tempfile
import numpy as np
from scipy.io import savemat
import _common  # noqa
from sidd_prepare import *
from raw_utils import pack_rggb

assert cfa_to_pattern([0, 1, 1, 2]) == 'RGGB' and cfa_to_pattern([1, 0, 2, 1]) == 'GRBG'
assert cfa_to_pattern([1, 2, 0, 1]) == 'GBRG' and cfa_to_pattern([2, 1, 1, 0]) == 'BGGR'
a, b, _ = parse_noise_profile([0.004, 4e-5, 0.0041, 4.2e-5, 0.0039, 3.8e-5])
assert abs(a - 0.004) < 1e-9 and abs(b - 4e-5) < 1e-9

rng = np.random.default_rng(0)
H = W = 1024
yy, xx = np.mgrid[:H, :W]
lum = np.clip(0.35 + 0.3 * np.sin(xx / 41) * np.cos(yy / 59), 0.02, 0.95)
# 构造一个 GRBG 排布的"相机":绿色相位更亮
phase = np.ones((H, W)); phase[0::2, 1::2] = 0.6; phase[1::2, 0::2] = 0.55      # GRBG:R 在 (0,1)、B 在 (1,0)
gt = np.clip(lum * phase * 1.0, 0, 1)
a_t, b_t = 0.004, 4e-5
noisy = a_t * rng.poisson(gt / a_t) + rng.normal(0, np.sqrt(b_t), gt.shape)

ok, _ = check_pattern(gt, 'GRBG'); assert ok
ok, _ = check_pattern(gt, 'RGGB'); assert not ok            # 声明错了应当被发现

with tempfile.TemporaryDirectory() as d:
    sc = os.path.join(d, '0001_S6'); os.makedirs(sc)
    savemat(f'{sc}/0001_NOISY_RAW_010.MAT', {'x': noisy.astype(np.float32)})
    savemat(f'{sc}/0001_GT_RAW_010.MAT', {'x': gt.astype(np.float32)})
    meta = {'metadata': {'UnknownTags': [{'ID': 50000, 'Value': np.array([1.0])},
                                         {'ID': 51041, 'Value': np.array([a_t, b_t, a_t, b_t, a_t, b_t])}],
                         'SubIFDs': {'CFAPattern2': np.array([1, 0, 2, 1])}}}
    savemat(f'{sc}/0001_METADATA_RAW_010.MAT', meta)
    m = load_mat(f'{sc}/0001_METADATA_RAW_010.MAT')
    npf, cfa = find_in_metadata(m)
    assert cfa_to_pattern(cfa) == 'GRBG', cfa
    assert abs(parse_noise_profile(npf)[0] - a_t) < 1e-9
    n2, g2 = load_mat(f'{sc}/0001_NOISY_RAW_010.MAT', 'x'), load_mat(f'{sc}/0001_GT_RAW_010.MAT', 'x')
    patches, info = process_scene(n2, g2, 'GRBG', m, size=128, per_image=3)
    print(info)
    assert len(patches) == 3 and patches[0]['noisy'].shape == (4, 128, 128)
    ea, eb = info['estimated_ab']
    assert abs(ea - a_t) / a_t < 0.15 and abs(eb - b_t) / b_t < 0.25, (ea, eb)   # 估计值应与 NoiseProfile 一致
    # 裁剪后 R 通道应来自"R 相位"(原图 (0,1) 位置)
    pk = pack_rggb(crop_to_rggb(g2, 'GRBG'))
    assert abs(pk[0].mean() / pk[1].mean() - 0.6) < 0.05, '裁剪后的通道顺序错误'
print('test_sidd_logic OK')
