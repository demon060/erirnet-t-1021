"""NTIRE 2025 rawir 数据集(HuggingFace: marcosv/rawir)的下载、检查、噪声统计与划分工具。

数据集卡片(我读到的信息,以你下载到的内容为准):
  * 多款手机:iPhoneX、SamsungS9、Samsung21、Google Pixel 7-9、Oppo vivo x90;总大小约 11.2GB;卡片标注 MIT 许可
  * RAW 已统一成 RGGB、已做黑白电平校正;切成 512x512x4 的块,文件名 {raw_id}_{patch_number}.npy,元数据 {raw_id}.pkl
  * 以 uint16 保存,归一化分母 max_val = 2**12-1 = 4095(不是 65535);另有 1024x1024x3 的 sRGB PNG(本工程用不到)
  * 场景含室内外、昼夜、不同 ISO 和快门 -> **不全是干净图**;论文训练集只取了低 ISO(<=400)、对焦清晰的图
卡片没有说明块的形状是 [h,w,4] 还是 [4,h,w]、通道顺序、pkl 的键名,本工具都做了自动识别/容错,请先用 inspect 核对。

子命令:
  download DIR [--include 文件名 ...]   用 huggingface_hub 下载并解压 zip(需要网络与 huggingface_hub,未经我验证)
  extract  ZIP [ZIP ...] --out DIR      解压你已经手动下载的 zip(每个 zip 解到 DIR/<zip 名>/,带路径越界防护)
  inspect  DIR [--n 5]                  看形状/范围/通道均值/元数据键,核对 RGGB 通道顺序
  report   DIR [--n 500]                估计每块的噪声水平与亮度,打印分位数,用来决定过滤阈值
  split    DIR --out lists/ [...]       按"设备+raw_id"(场景)划分 train/val/test 列表,可按 ISO/噪声/亮度过滤
"""
import argparse, glob, hashlib, os, pickle, sys, zipfile
import numpy as np
import _common  # noqa
from raw_utils import to_chw, load_packed

MAX_VAL = 4095.0


def find_npy(root):
    out = []
    for f in glob.glob(os.path.join(root, '**', '*.npy'), recursive=True):
        parts = f.split(os.sep)
        if '__MACOSX' in parts or os.path.basename(f).startswith('._'):      # macOS 压缩时附带的资源文件,不是数据
            continue
        out.append(f)
    return sorted(out)


def scene_key(path, root):
    """(相对目录, raw_id):文件名为 {raw_id}_{patch}.npy。不同设备/子目录里 raw_id 可能重复(例如一个 zip 里同时有
    iPhone X 和 Samsung S9),所以用完整的相对目录而不只是第一级。"""
    rel = os.path.relpath(path, root)
    dev = os.path.dirname(rel)
    stem = os.path.splitext(os.path.basename(path))[0]
    return dev, stem.rsplit('_', 1)[0]


def estimate_noise(p):
    """用两个绿通道之差估计噪声标准差(两个 G 对同一信号采样,差值只剩噪声和很小的梯度项)。
    p: [4,h,w] 归一化,通道序 R,G1,G2,B(若实际顺序不同,请先用 inspect 核对)。返回 (sigma, 亮度均值)。"""
    d = (p[1] - p[2]).ravel()
    sigma = 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)
    return float(sigma), float(p.mean())


def find_iso(meta):
    """在元数据里递归找 ISO(键名猜测:iso / isospeed...);找不到返回 None。"""
    if isinstance(meta, dict):
        for k, v in meta.items():
            if str(k).lower().replace('_', '') in ('iso', 'isospeed', 'isospeedratings', 'isovalue'):
                try:
                    return float(np.asarray(v).ravel()[0])
                except Exception:
                    pass
        for v in meta.values():
            r = find_iso(v)
            if r is not None:
                return r
    elif isinstance(meta, (list, tuple)):
        for v in meta:
            r = find_iso(v)
            if r is not None:
                return r
    return None


def load_meta(path):
    pkl = os.path.join(os.path.dirname(path), os.path.splitext(os.path.basename(path))[0].rsplit('_', 1)[0] + '.pkl')
    if os.path.exists(pkl):
        with open(pkl, 'rb') as f:
            return pickle.load(f)                 # 注意:pickle 可执行任意代码,只加载你信任的来源
    return None


def split_of(key, val, test):
    h = int(hashlib.md5('/'.join(key).encode()).hexdigest(), 16) % 10000 / 10000.0
    return 'test' if h < test else ('val' if h < test + val else 'train')


def cmd_download(A):
    from huggingface_hub import snapshot_download
    os.makedirs(A.dir, exist_ok=True)
    snapshot_download(repo_id='marcosv/rawir', repo_type='dataset', local_dir=A.dir,
                      allow_patterns=A.include or None)
    for z in glob.glob(os.path.join(A.dir, '**', '*.zip'), recursive=True):
        out = os.path.splitext(z)[0]
        if not os.path.isdir(out):
            print('unzip', z)
            with zipfile.ZipFile(z) as zf:
                zf.extractall(out if not any(n.split('/')[0] == os.path.basename(out) for n in zf.namelist()) else os.path.dirname(z))


def safe_extract(zip_path, dest):
    """解压 zip 到 dest,拒绝解压到 dest 之外的路径(zip-slip),跳过 __MACOSX。返回 (解压文件数, 被拒绝的条目)。"""
    n, rejected = 0, []
    base = os.path.realpath(dest)
    os.makedirs(base, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            name = info.filename
            if name.startswith('__MACOSX/') or os.path.basename(name).startswith('._'):
                continue
            target = os.path.realpath(os.path.join(base, name))
            if target != base and not target.startswith(base + os.sep):
                rejected.append(name)
                continue
            if info.is_dir():
                os.makedirs(target, exist_ok=True)
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with zf.open(info) as src, open(target, 'wb') as dst:
                while True:
                    chunk = src.read(1 << 20)
                    if not chunk:
                        break
                    dst.write(chunk)
            n += 1
    return n, rejected


def cmd_extract(A):
    for z in A.zips:
        out = os.path.join(A.out, os.path.splitext(os.path.basename(z))[0])
        if os.path.isdir(out) and os.listdir(out) and not A.force:
            print(f'{out} 已存在且非空,跳过(用 --force 重新解压)')
            continue
        print('解压', z, '->', out)
        n, rej = safe_extract(z, out)
        print(f'  {n} 个文件' + (f',拒绝了 {len(rej)} 个越界路径: {rej[:3]}' if rej else ''))
    nz = [f for f in glob.glob(os.path.join(A.out, '**', '*.zip'), recursive=True)]
    if nz:
        print('提示:解压出的内容里还有 zip 文件(嵌套压缩包),需要对它们再运行一次 extract:', nz[:5])
    print('完成。下一步:inspect', A.out)


def cmd_inspect(A):
    files = find_npy(A.dir)
    print(f'找到 {len(files)} 个 npy')
    for f in files[:A.n]:
        a = np.load(f)
        p = to_chw(a).astype(np.float32) / MAX_VAL
        s, m = estimate_noise(p)
        print(f'{os.path.relpath(f, A.dir)}: shape {a.shape} dtype {a.dtype} range [{a.min()}, {a.max()}] '
              f'通道均值 R/G1/G2/B = {[round(float(c.mean()), 4) for c in p]}  噪声估计 {s:.5f}')
    meta = load_meta(files[0]) if files else None
    print('元数据:', None if meta is None else (list(meta.keys()) if isinstance(meta, dict) else type(meta)))
    print('ISO(猜测的键名):', None if meta is None else find_iso(meta))
    print('检查要点:日光场景下 G1、G2 均值应明显高于 R、B;若 R 或 B 最高,通道顺序与假设(R,G1,G2,B)不符。'
          '最终用 viz_raw.py --max-val=4095 出图目检颜色。')


def cmd_report(A):
    files = find_npy(A.dir)
    rng = np.random.default_rng(0)
    pick = [files[i] for i in rng.choice(len(files), min(A.n, len(files)), replace=False)]
    st = np.array([estimate_noise(load_packed(f, MAX_VAL)) for f in pick])
    for name, col in (('噪声 sigma', 0), ('亮度均值', 1)):
        q = np.percentile(st[:, col], [5, 25, 50, 75, 95])
        print(f'{name}: 5/25/50/75/95 分位 = ' + ' '.join(f'{v:.5f}' for v in q))
    print('用它们决定 split 的 --max-sigma(过滤噪声大的块)和 --min-mean/--max-mean(过滤过暗/过曝的块)。')


def cmd_split(A):
    files = find_npy(A.dir)
    os.makedirs(A.out, exist_ok=True)
    out = {'train': [], 'val': [], 'test': []}
    skipped = {'iso': 0, 'noise': 0, 'mean': 0, 'sat': 0, 'bad': 0}
    meta_cache = {}
    for f in files:
        key = scene_key(f, A.dir)
        if A.max_iso is not None:
            if key not in meta_cache:
                m = load_meta(f)
                meta_cache[key] = None if m is None else find_iso(m)
            iso = meta_cache[key]
            if iso is None:
                print('警告:找不到 ISO,忽略 --max-iso 过滤:', key); A.max_iso = None
            elif iso > A.max_iso:
                skipped['iso'] += 1; continue
        if A.max_sigma is not None or A.min_mean is not None or A.max_mean is not None or A.max_sat is not None:
            try:
                p = load_packed(f, MAX_VAL)
            except Exception as e:
                skipped['bad'] += 1
                if skipped['bad'] <= 3:
                    print('无法读取(形状不是 packed 4 通道?)', f, type(e).__name__, e)
                continue
            s, m = estimate_noise(p)
            if A.max_sigma is not None and s > A.max_sigma:
                skipped['noise'] += 1; continue
            if (A.min_mean is not None and m < A.min_mean) or (A.max_mean is not None and m > A.max_mean):
                skipped['mean'] += 1; continue
            if A.max_sat is not None and float((p > 0.98).mean()) > A.max_sat:
                skipped['sat'] += 1; continue
        rel_dir = os.path.dirname(os.path.relpath(f, A.dir))
        if A.test_dirs and any(t in rel_dir for t in A.test_dirs):
            sp = 'test'                                           # 整台设备留作测试(例如训练只用 iPhone X/Galaxy S9,测 vivo X90)
        else:
            sp = split_of(key, A.val, 0.0 if A.test_dirs else A.test)
        out[sp].append(os.path.abspath(f))
    for k, v in out.items():
        with open(os.path.join(A.out, f'{k}.txt'), 'w') as fh:
            fh.write('\n'.join(v) + '\n')
    print({k: len(v) for k, v in out.items()}, '被过滤:', skipped)
    print('划分按(设备目录, raw_id)的哈希进行,同一场景的所有块在同一个集合里。')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('download'); p.add_argument('dir'); p.add_argument('--include', nargs='*')
    p = sub.add_parser('extract'); p.add_argument('zips', nargs='+'); p.add_argument('--out', required=True)
    p.add_argument('--force', action='store_true')
    p = sub.add_parser('inspect'); p.add_argument('dir'); p.add_argument('--n', type=int, default=5)
    p = sub.add_parser('report'); p.add_argument('dir'); p.add_argument('--n', type=int, default=500)
    p = sub.add_parser('split'); p.add_argument('dir'); p.add_argument('--out', required=True)
    p.add_argument('--val', type=float, default=0.05); p.add_argument('--test', type=float, default=0.05)
    p.add_argument('--test-dirs', nargs='*', default=None, help='相对目录里包含这些子串的文件整体划入 test(按设备留出);给了它,test 不再按哈希抽取')
    p.add_argument('--max-iso', type=float, default=None, help='论文训练集只取低 ISO(<=400);需要元数据里有 ISO')
    p.add_argument('--max-sigma', type=float, default=None); p.add_argument('--min-mean', type=float, default=None)
    p.add_argument('--max-mean', type=float, default=None); p.add_argument('--max-sat', type=float, default=None)
    A = ap.parse_args()
    {'download': cmd_download, 'extract': cmd_extract, 'inspect': cmd_inspect, 'report': cmd_report, 'split': cmd_split}[A.cmd](A)


if __name__ == '__main__':
    main()
