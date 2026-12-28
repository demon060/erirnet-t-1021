"""rawir 工具的逻辑测试(合成一个"rawir 风格"目录:HWC uint16、/4095、{raw_id}_{patch}.npy、{raw_id}.pkl)。只需 numpy。"""
import os, pickle, tempfile, types, sys
import numpy as np
import _common  # noqa
import rawir_tools as T
from raw_utils import load_packed, expand_files, to_chw, crop_aug

rng = np.random.default_rng(0)
yy, xx = np.mgrid[:128, :128]


def make_patch(sigma, level=0.4):
    base = level + 0.15 * np.sin(xx / 13.0) * np.cos(yy / 17.0)
    ch = np.stack([base * 0.8, base, base, base * 0.7])                   # R,G1,G2,B:绿色最亮
    ch = ch + rng.normal(0, sigma, ch.shape)
    return (np.clip(ch, 0, 1).transpose(1, 2, 0) * 4095).astype(np.uint16)   # HWC,uint16,/4095


with tempfile.TemporaryDirectory() as d:
    for dev in ('iphone-x', 'oppo-x90'):
        for raw_id in range(6):
            os.makedirs(f'{d}/{dev}', exist_ok=True)
            noisy_scene = raw_id % 3 == 0
            iso = 1600 if noisy_scene else 100
            for patch in range(2):
                np.save(f'{d}/{dev}/{raw_id}_{patch}.npy', make_patch(0.03 if noisy_scene else 0.003))
            pickle.dump({'camera': dev, 'exif': {'ISOSpeedRatings': iso}}, open(f'{d}/{dev}/{raw_id}.pkl', 'wb'))
    files = T.find_npy(d)
    assert len(files) == 24
    # 布局与归一化
    a = np.load(files[0]); assert a.shape == (128, 128, 4) and a.dtype == np.uint16
    p = load_packed(files[0], T.MAX_VAL); assert p.shape == (4, 128, 128) and 0 <= p.min() and p.max() <= 1
    assert abs(p[1].mean() - 0.4) < 0.05                                         # 按 4095 归一化后绿色约 0.4;按 65535 会错 16 倍
    # 噪声估计能区分干净/噪声场景
    s_clean, _ = T.estimate_noise(load_packed(f'{d}/iphone-x/1_0.npy', T.MAX_VAL))
    s_noisy, _ = T.estimate_noise(load_packed(f'{d}/iphone-x/0_0.npy', T.MAX_VAL))
    print(f'噪声估计: 干净场景 {s_clean:.4f}(真值 0.003)  噪声场景 {s_noisy:.4f}(真值 0.03)')
    assert abs(s_clean - 0.003) < 0.002 and abs(s_noisy - 0.03) < 0.006
    # 元数据 ISO 与场景键
    assert T.find_iso(T.load_meta(files[0])) == 1600.0
    assert T.scene_key(f'{d}/oppo-x90/3_1.npy', d) == ('oppo-x90', '3')
    # 划分:同一场景的块必须在同一集合;ISO 过滤
    out = os.path.join(d, 'lists')
    A = types.SimpleNamespace(dir=d, out=out, val=0.25, test=0.25, test_dirs=None, max_iso=400.0, max_sigma=None, min_mean=None, max_mean=None, max_sat=None)
    T.cmd_split(A)
    lists = {k: expand_files(f'{out}/{k}.txt') for k in ('train', 'val', 'test')}
    assert sum(len(v) for v in lists.values()) == 16                              # 24 块里 8 块(ISO 1600 的场景)被滤掉
    seen = {}
    for k, v in lists.items():
        for f in v:
            key = T.scene_key(f, d); assert seen.setdefault(key, k) == k, '同一场景跨了集合'
    A = types.SimpleNamespace(dir=d, out=out, val=0.0, test=0.0, test_dirs=None, max_iso=None, max_sigma=0.01, min_mean=None, max_mean=None, max_sat=None)
    T.cmd_split(A); assert len(expand_files(f'{out}/train.txt')) == 16            # 按噪声估计过滤也能得到同样结果
    # 按设备留出:oppo-x90 整体进 test,iphone-x 不进 test
    A = types.SimpleNamespace(dir=d, out=out, val=0.2, test=0.2, test_dirs=['oppo'], max_iso=None, max_sigma=None, min_mean=None, max_mean=None, max_sat=None)
    T.cmd_split(A)
    te, tr = expand_files(f'{out}/test.txt'), expand_files(f'{out}/train.txt') + expand_files(f'{out}/val.txt')
    assert te and all('oppo' in f for f in te) and tr and not any('oppo' in f for f in tr)
    # 训练采样:块恰为 patch(128 块、patch 128),HWC + /4095
    c = crop_aug(load_packed(files[0], T.MAX_VAL), 128, rng, True); assert c.shape == (4, 128, 128)

# 本地 zip 解压:正常文件、__MACOSX 垃圾、路径越界(zip-slip)
import zipfile, io
with tempfile.TemporaryDirectory() as d:
    zp = f'{d}/iphonex-samsungs9.zip'
    buf = io.BytesIO(); np.save(buf, make_patch(0.003))
    with zipfile.ZipFile(zp, 'w') as zf:
        zf.writestr('iphone-x-part2/0_3.npy', buf.getvalue())
        zf.writestr('samsung-s9/0_3.npy', buf.getvalue())                 # 与 iPhone 的 raw_id 重复
        zf.writestr('__MACOSX/iphone-x-part2/._0_3.npy', b'junk')
        zf.writestr('../evil.npy', buf.getvalue())
    out = f'{d}/raw'
    A = types.SimpleNamespace(zips=[zp], out=out, force=False)
    T.cmd_extract(A)
    assert not os.path.exists(f'{d}/evil.npy'), 'zip-slip 防护失败'
    fs = T.find_npy(out); assert len(fs) == 2, fs                        # __MACOSX 里的垃圾被忽略
    keys = {T.scene_key(f, out) for f in fs}; assert len(keys) == 2, keys  # 两个设备的同名 raw_id 不会撞键
    T.cmd_extract(A)                                                      # 再次运行应跳过
print('test_rawir_logic OK')
