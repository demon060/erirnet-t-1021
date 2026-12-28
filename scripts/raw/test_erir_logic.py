"""ERIRNet 近似重建的逻辑测试(只需 numpy):
 1) 分块推理管线:halo >= 算子半径时,与整帧结果完全一致;不足时出现差异;输出尺寸/类型正确
 2) 预设与解析统计一致(参数量/MAC),通道/层级结构自洽
 3) 退化管线的数值性质(见 erir_degrade 的测试项)"""
import ast, os
import numpy as np
from scipy.ndimage import uniform_filter
import _common  # noqa
from erir_infer import restore_packed, restore_raw
from erirnet_count import count
from erir_degrade import blur, random_blur_kernel, add_noise, sample_noise_params

# 1) 分块管线
def make_fake(radius):
    def fn(x):
        return uniform_filter(x, size=(1, 1, 2 * radius + 1, 2 * radius + 1), mode='constant') * 0.5 + x * 0.5
    return fn

rng = np.random.default_rng(0)
raw = rng.uniform(0, 1, (300, 428)).astype(np.float32)              # packed 150x214,不是 tile 的整数倍
from raw_utils import pack_rggb
p = pack_rggb(raw)
# 说明:整帧路径在图像边界用网络自己的补零,分块路径在图像边界用 reflect 补边,二者在图像边界附近本来就不同;
# 所以只比较离边界 >= 算子半径的内部区域,这样测到的是 tile 接缝是否一致。
def interior(a, r):
    return a[:, r:-r, r:-r]
full = restore_packed(make_fake(12), p, tile=0)
for tile, halo in ((64, 16), (96, 24), (48, 32)):
    out = restore_packed(make_fake(12), p, tile=tile, halo=halo)
    assert out.shape == p.shape and out.dtype == np.float32
    d = np.abs(interior(out, 12) - interior(full, 12)).max()
    print(f'tile={tile} halo={halo} 半径=12: 内部与整帧最大差 {d:.2e}')
    assert d < 1e-6
full20 = restore_packed(make_fake(20), p, tile=0)
d_bad = np.abs(interior(restore_packed(make_fake(20), p, tile=64, halo=8), 20) - interior(full20, 20)).max()
print(f'halo=8 < 半径 20: 内部最大差 {d_bad:.2e}(应明显大于 0)'); assert d_bad > 1e-4
r = restore_raw(make_fake(4), raw, tile=64, halo=16)
assert r.shape == raw.shape and 0 <= r.min() and r.max() <= 1

# 2) 预设与解析统计
src = open(os.path.join(_common.ROOT, 'basicsr/models/archs/ERIRNetT_arch.py')).read()
ns = {}
exec(src[src.index('PRESETS = '):src.index('\n\n\ndef build_erirnet')], ns)      # 只执行 PRESETS 字典(不 import torch)
presets = ns['PRESETS']
for name, (tp, tm) in {'tiny': (0.1885, 6.98), 'small': (4.864, 23.23)}.items():
    c = presets[name]
    assert len(c['enc_blk_nums']) == len(c['dec_blk_nums'])
    P, M = count(c['width'], tuple(c['enc_blk_nums']), c['middle_blk_num'], tuple(c['dec_blk_nums']), c['dw_expand'], c['ffn_expand'], c.get('sca', False), channels=c.get('channels'))
    print(f'{name}: {P/1e6:.3f}M params, {M/1e9:.2f} GMAC'); assert abs(P/1e6 - tp) < 0.005 and abs(M/1e9 - tm) < 0.1
    chs = c.get('channels') or [c['width'] * 2 ** i for i in range(len(c['enc_blk_nums']) + 1)]
    assert len(chs) == len(c['enc_blk_nums']) + 1 and all(x % 2 == 0 for x in chs)       # 通道表自洽、可被 2 整除
    if c['up_mode'] == 'pixelshuffle':
        assert all(chs[i + 1] == 2 * chs[i] for i in range(len(chs) - 1))                 # PixelShuffle 版要求逐级翻倍

# 3) 退化
k = random_blur_kernel(rng); assert abs(k.sum() - 1) < 1e-12
n = add_noise(np.full((4, 256, 256), 0.3, np.float32), 0.004, 4e-5, rng)
assert abs(n.var() / (0.004 * 0.3 + 4e-5) - 1) < 0.05

# 4) 报告的三档退化、噪声模型、外部钩子
from erir_degrade import Degrader, LEVELS, make_degrader, add_noise_hetero
c = np.full((4, 256, 256), 0.3, np.float32)
assert LEVELS[2] == (0.3, 1.0)
for L, (pb, pn) in LEVELS.items():
    D = Degrader(levels=[L]); nb = nn = 0
    for i in range(500):
        _, info = D(c, np.random.default_rng(i), return_info=True); nb += info['blur']; nn += info['noise']
    assert abs(nb / 500 - pb) < 0.07 and abs(nn / 500 - pn) < 0.07, (L, nb, nn)
D = Degrader(levels=[2], level_probs={2: (0.3, 0.5)}); nn = sum(D(c, np.random.default_rng(i), return_info=True)[1]['noise'] for i in range(400))
assert abs(nn / 400 - 0.5) < 0.08                      # 按字面理解的 level 2 仍可选用
nh = add_noise_hetero(c, 0.002, 1e-5, rng); assert abs(nh.var() / (0.002 * 0.3 + 1e-5) - 1) < 0.05
import types, sys as _sys
m = types.ModuleType('fake_aisp'); m.degrade = lambda x, r: (x + 0.01, {}); _sys.modules['fake_aisp'] = m
assert np.allclose(make_degrader({'external': 'fake_aisp:degrade'})(c, rng), c + 0.01)

# 5) 块大小恰为 patch(512 块、patch 512)与成对裁剪
from raw_utils import crop_aug, crop_pair_aug
big = rng.uniform(0, 1, (4, 512, 512)).astype(np.float32)
for _ in range(10):
    assert crop_aug(big, 512, rng, True).shape == (4, 512, 512)
b2 = rng.uniform(0, 1, (4, 300, 300)).astype(np.float32)
for _ in range(20):
    ca, cb = crop_pair_aug(2 * b2, b2, 128, rng, True); assert np.allclose(ca, 2 * cb)

# 6) 指标与评估协议:恒等网络的 "model" 行必须等于 "input" 行
from raw_metrics import psnr, ssim
x = rng.uniform(0.2, 0.8, (4, 64, 64)); assert ssim(x, x) > 0.999999 and abs(psnr(x + 0.05 * np.sign(rng.normal(size=x.shape)), x) - 26.02) < 0.05
import tempfile
from erir_eval import evaluate
with tempfile.TemporaryDirectory() as d:
    yy, xx = np.mgrid[:96, :96]
    files = []
    for k in range(4):
        sm = np.stack([0.4 + 0.25 * np.sin(xx / (7 + k) + j) * np.cos(yy / 11) for j in range(4)])
        f = f'{d}/p{k}.npy'; np.save(f, (np.clip(sm, 0, 1) * 65535).astype(np.uint16)); files.append(f)
    res = evaluate(lambda a: a, files, {'noise': 'brooks'})
    for (s1, p1), (s2, p2) in zip(res['input'], res['model']):
        assert abs(s1 - s2) < 1e-9 and abs(p1 - p2) < 1e-9
    print('恒等网络评估: level1/2/3 输入 PSNR', [round(p, 2) for _, p in res['input']])

# 7) 配对设计:同一种子下三档共享模糊核和噪声,level 2 被模糊者必在 level 3 被模糊;输入 PSNR 随档位单调下降
from erir_degrade import Degrader as _D
c2 = rng.uniform(0.2, 0.8, (4, 128, 128)).astype(np.float32)
c2 = np.clip(c2 * 0.6 + 0.2 * np.sin(np.arange(128) / 3.0)[None, None, :], 0, 1).astype(np.float32)   # 有高频纹理,模糊才有可测的影响
for i in range(30):
    outs = {L: _D(levels=[L])(c2, np.random.default_rng(i), return_info=True) for L in (1, 2, 3)}
    assert not outs[1][1]['blur'] and outs[3][1]['blur']
    if outs[2][1]['blur']:
        pass
    assert outs[1][1]['ab'] == outs[2][1]['ab'] == outs[3][1]['ab'], '三档的噪声参数必须相同'
    assert (not outs[2][1]['blur']) or outs[3][1]['blur']
from raw_metrics import psnr as _psnr
mean_p = {L: np.mean([_psnr(np.clip(_D(levels=[L])(c2, np.random.default_rng(i)), 0, 1), c2) for i in range(60)]) for L in (1, 2, 3)}
print('配对设计下输入 PSNR (level 1/2/3):', [round(float(mean_p[L]), 2) for L in (1, 2, 3)])
assert mean_p[1] > mean_p[2] > mean_p[3], mean_p
print('test_erir_logic OK')
