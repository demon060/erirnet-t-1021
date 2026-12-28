"""让 scripts/raw/*.py 在仓库根目录之外也能直接运行,且不依赖 basicsr 包的重型 __init__。"""
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
for sub in ('basicsr/utils', 'basicsr/models/archs', 'basicsr/data'):
    p = os.path.join(ROOT, sub)
    if p not in sys.path:
        sys.path.insert(0, p)


def load_noise_table(d):
    """优先读 noise_table_json(calib_noise.py 输出),否则用 yml 里的 noise_table。返回 [[a,b],...]"""
    import json
    pj = d.get('noise_table_json')
    if pj and os.path.exists(pj):
        t = json.load(open(pj))
        return [[e['a'], e['b']] for e in t['gains']] if isinstance(t, dict) else t
    return d['noise_table']
