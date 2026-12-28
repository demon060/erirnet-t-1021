"""SIDD(RAW)准备:读取噪声/干净 RAW、识别 Bayer 排布、解析 DNG NoiseProfile,输出真实噪声对 npz
(与 sid_prepare.py pairs 的输出格式相同,可直接用于 RawPairDataset)。

目录假设(SIDD Small/Medium 的 Raw 版,每个场景一个文件夹,以实际下载内容为准):
  <root>/<scene>/*NOISY_RAW*.MAT, *GT_RAW*.MAT, *METADATA_RAW*.MAT      (MAT 里数据变量名默认 'x')
用法:
  python scripts/raw/sidd_prepare.py --root SIDD_Small_Raw/Data --out datasets/sidd_pairs/val [--pattern RGGB]
未给 --pattern 时,从元数据里找 CFAPattern2;找不到则报错,不会猜。
本脚本的"真实 SIDD 文件读取"部分未在真实数据上验证(我的环境没有该数据),逻辑部分有合成数据测试(test_sidd_logic.py)。
"""
import os, re, glob, argparse
import numpy as np
import _common  # noqa
from raw_utils import GAT, pack_rggb
from sid_prepare import estimate_ab

CFA2PAT = {(0, 1, 1, 2): 'RGGB', (1, 0, 2, 1): 'GRBG', (1, 2, 0, 1): 'GBRG', (2, 1, 1, 0): 'BGGR'}   # DNG: 0=R 1=G 2=B
PAT2SHIFT = {'RGGB': (0, 0), 'GRBG': (0, 1), 'GBRG': (1, 0), 'BGGR': (1, 1)}


def cfa_to_pattern(cfa4):
    return CFA2PAT.get(tuple(int(v) for v in np.asarray(cfa4).ravel()[:4]))


def check_pattern(raw, pattern):
    """粗检:日光下两个绿色相位的均值通常最高,且二者位于同一条对角线。
    返回 (是否与声明的 pattern 一致, 各相位均值)。只作告警,不能替代 demosaic 目检。"""
    m = np.array([[raw[0::2, 0::2].mean(), raw[0::2, 1::2].mean()], [raw[1::2, 0::2].mean(), raw[1::2, 1::2].mean()]])
    diag_a, diag_b = m[0, 0] + m[1, 1], m[0, 1] + m[1, 0]
    g_on_main = diag_a > diag_b                       # 绿色在 (0,0)/(1,1)?
    declared_main = pattern in ('GRBG', 'GBRG')
    return g_on_main == declared_main, m


def parse_noise_profile(vals):
    """DNG NoiseProfile:(S,O) 成对出现,每个颜色平面一对(或只有一对);模型 var = S*x + O,x 为 [0,1] 归一化值。
    返回 (a, b, 各平面列表)。"""
    v = np.asarray(vals, np.float64).ravel()
    if v.size < 2 or v.size % 2:
        return None
    pairs = v.reshape(-1, 2)
    return float(pairs[:, 0].mean()), float(pairs[:, 1].mean()), pairs.tolist()


def _walk(obj, depth=0):
    """遍历 loadmat 返回的嵌套结构(dict / mat_struct / 对象数组),产出 (key, value)"""
    if depth > 8:
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k, v
            yield from _walk(v, depth + 1)
    elif hasattr(obj, '_fieldnames'):
        for k in obj._fieldnames:
            v = getattr(obj, k)
            yield k, v
            yield from _walk(v, depth + 1)
    elif isinstance(obj, np.ndarray) and obj.dtype == object:
        for v in obj.ravel():
            yield from _walk(v, depth + 1)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _walk(v, depth + 1)


def find_in_metadata(meta):
    """返回 (noise_profile 值数组或 None, CFAPattern2 或 None)"""
    npf, cfa = None, None
    for k, v in _walk(meta):
        if k == 'CFAPattern2' and cfa is None:
            cfa = v
        if k == 'NoiseProfile' and npf is None:
            npf = v
    # DNG 未知标签常以 [{ID:51041, Value:[...]}, ...] 形式存放
    ids = {}
    for obj in _iter_structs(meta):
        i, val = _get(obj, 'ID'), _get(obj, 'Value')
        if i is not None and val is not None:
            ids[int(np.asarray(i).ravel()[0])] = val
    if npf is None and 51041 in ids:
        npf = ids[51041]
    return npf, cfa


def _get(o, k):
    if isinstance(o, dict):
        return o.get(k)
    return getattr(o, k, None)


def _iter_structs(obj, depth=0):
    if depth > 8:
        return
    if isinstance(obj, dict):
        yield obj
        for v in obj.values():
            yield from _iter_structs(v, depth + 1)
    elif hasattr(obj, '_fieldnames'):
        yield obj
        for k in obj._fieldnames:
            yield from _iter_structs(getattr(obj, k), depth + 1)
    elif isinstance(obj, np.ndarray) and obj.dtype == object:
        for v in obj.ravel():
            yield from _iter_structs(v, depth + 1)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _iter_structs(v, depth + 1)


def load_mat(path, var=None):
    from scipy.io import loadmat
    try:
        d = loadmat(path, squeeze_me=True, struct_as_record=False)
    except NotImplementedError:                       # v7.3 (HDF5)
        import h5py
        with h5py.File(path, 'r') as f:
            return {k: np.array(f[k]).T for k in f.keys() if not k.startswith('#')}
    d = {k: v for k, v in d.items() if not k.startswith('__')}
    return d[var] if var else d


def crop_to_rggb(raw, pattern):
    dy, dx = PAT2SHIFT[pattern]
    raw = raw[dy:, dx:]
    return raw[:raw.shape[0] // 2 * 2, :raw.shape[1] // 2 * 2]


def process_scene(noisy, gt, pattern, meta=None, size=256, per_image=8, rng=None, max_sigma=0.1, black=0.0, white=1.0):
    """noisy/gt: [H,W] 原始 RAW(默认已归一化到 [0,1];否则传 black/white)。返回 (patch 字典列表, 信息字典)"""
    rng = rng or np.random.default_rng(0)
    noisy = (noisy.astype(np.float32) - black) / (white - black)
    gt = (gt.astype(np.float32) - black) / (white - black)
    ok, means = check_pattern(gt, pattern)
    info = {'pattern_ok': bool(ok), 'phase_means': means.round(4).tolist()}
    pn, pg = pack_rggb(crop_to_rggb(noisy, pattern)), pack_rggb(crop_to_rggb(gt, pattern))
    npf = find_in_metadata(meta)[0] if meta is not None else None
    prof = parse_noise_profile(npf) if npf is not None else None
    idx = rng.choice(pg[0].size, min(400000, pg[0].size), replace=False)
    est = estimate_ab(pn[0].ravel()[idx], pg[0].ravel()[idx])   # 同曝光,无需亮度比
    info['profile_ab'] = prof[:2] if prof else None
    info['estimated_ab'] = est[:2] if est else None
    ab = prof[:2] if prof else (est[:2] if est else None)       # 优先用 DNG 给出的值
    if ab is None:
        info['skip'] = '无噪声参数'; return [], info
    sigma = GAT(*ab).sigma
    info['sigma_g'] = sigma
    if sigma > max_sigma:
        info['skip'] = f'sigma_g={sigma:.3f} 超出 int8 输入网格范围'; return [], info
    _, h, w = pg.shape
    out = []
    for _ in range(per_image):
        y, x = rng.integers(h - size + 1), rng.integers(w - size + 1)
        out.append({'noisy': pn[:, y:y + size, x:x + size], 'clean': pg[:, y:y + size, x:x + size], 'ab': np.array(ab)})
    return out, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--pattern', choices=list(PAT2SHIFT), default=None)
    ap.add_argument('--var', default='x'); ap.add_argument('--size', type=int, default=256)
    ap.add_argument('--per-image', type=int, default=8); ap.add_argument('--max-sigma', type=float, default=0.1)
    ap.add_argument('--black', type=float, default=0.0); ap.add_argument('--white', type=float, default=1.0)
    A = ap.parse_args()
    os.makedirs(A.out, exist_ok=True)
    rng = np.random.default_rng(0)
    kept = 0
    for nf in sorted(glob.glob(os.path.join(A.root, '**', '*NOISY_RAW*.MAT'), recursive=True)):
        gf = re.sub('NOISY_RAW', 'GT_RAW', nf)
        mf = re.sub('NOISY_RAW', 'METADATA_RAW', nf)
        if not (os.path.exists(gf) and os.path.exists(mf)):
            print('缺少配套文件,跳过', nf); continue
        noisy, gt = load_mat(nf, A.var), load_mat(gf, A.var)
        meta = load_mat(mf)
        pat = A.pattern
        if pat is None:
            cfa = find_in_metadata(meta)[1]
            pat = cfa_to_pattern(cfa) if cfa is not None else None
            if pat is None:
                raise SystemExit(f'{mf}: 找不到 CFAPattern2,请用 --pattern 指定(并先用 demosaic 目检确认)')
        if noisy.max() > 1.5 and A.white == 1.0:
            print(f'警告:{nf} 数值最大 {noisy.max():.1f},可能未归一化,请用 --black/--white')
        patches, info = process_scene(noisy, gt, pat, meta, A.size, A.per_image, rng, A.max_sigma, A.black, A.white)
        print(os.path.basename(os.path.dirname(nf)), pat, info)
        if not info['pattern_ok']:
            print('  警告:均值检查与声明的 Bayer 排布不一致,请 demosaic 目检')
        stem = os.path.splitext(os.path.basename(nf))[0] + '_' + re.sub(r'\W', '', os.path.basename(os.path.dirname(nf)))[:20]
        for j, p in enumerate(patches):
            np.savez(f'{A.out}/{stem}_{j}.npz', noisy=p['noisy'].astype(np.float32), clean=p['clean'].astype(np.float32), ab=p['ab'])
        kept += bool(patches)
    print('保留场景:', kept)


if __name__ == '__main__':
    main()
