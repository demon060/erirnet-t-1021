"""C 前后处理对拍(只需 numpy + gcc):
 1) tile 输入:C 的 int8 tile 与 Python 的 tile_input 逐元素比较;
 2) 整帧:C 用"常数残差"桩网络输出,与 Python denoise_raw(同样常数残差)比较,差应在 ±1~2 码值内。
用法(在仓库根目录): python scripts/raw/verify_c.py"""
import os, subprocess, tempfile
import numpy as np
import _common
from raw_utils import pack_rggb, GAT, SIGMA_REF, quant_in_int8
from raw_infer import denoise_raw

ROOT = _common.ROOT
CDIR = os.path.join(ROOT, 'deploy', 'c')


def run(W, H, a, b, bl, wl, res_q, core=48, halo=16):
    subprocess.check_call(['make', '-C', CDIR, 'clean'], stdout=subprocess.DEVNULL)
    subprocess.check_call(['make', '-C', CDIR, f'CFLAGS=-O2 -DNAF_CORE={core} -DNAF_HALO={halo}'], stdout=subprocess.DEVNULL)
    with tempfile.TemporaryDirectory() as d:
        subprocess.check_call([os.path.join(CDIR, 'test_loadstore'), str(W), str(H), repr(a), repr(b),
                               str(bl), str(wl), str(res_q), d], stdout=subprocess.DEVNULL)
        frame = np.fromfile(f'{d}/frame.u16', np.uint16).reshape(H, W)
        out = np.fromfile(f'{d}/out.u16', np.uint16).reshape(H, W)
        T = core + 2 * halo
        tile = np.fromfile(f'{d}/tile_1_1.i8', np.int8).reshape(5, T, T)
    # Python 参考
    raw = (frame.astype(np.float32) - bl) / (wl - bl)
    r = res_q / 16.0
    fn = lambda x: np.full((1, 4, x.shape[2], x.shape[3]), r, np.float32)
    ref = denoise_raw(fn, raw, a, b, core, halo, quant_out=True)
    ref_code = np.floor(ref.astype(np.float64) * (wl - bl) + bl + 0.5)
    diff = np.abs(out.astype(np.int64) - ref_code.astype(np.int64))
    # tile 输入
    gat = GAT(a, b)
    g = gat.fwd(pack_rggb(raw)).astype(np.float32)
    h, w = g.shape[1:]
    gp = np.pad(g, ((0, 0), (halo, halo + (-h) % core), (halo, halo + (-w) % core)), mode='reflect')
    ref_tile = np.concatenate([quant_in_int8(gp[:, core:core + T, core:core + T]),
                               np.full((1, T, T), quant_in_int8(min(gat.sigma / SIGMA_REF, 1.0)), np.int8)])
    tdiff = np.abs(tile.astype(int) - ref_tile.astype(int))
    return diff, tdiff


if __name__ == '__main__':
    ok = True
    for res_q in (0, 16, -24):
        diff, tdiff = run(200, 136, 0.004, 4e-5, 64, 4095, res_q)
        print(f'res_q={res_q:>4}: 整帧最大差 {diff.max()} 码值, >1 的像素 {(diff > 1).sum()}; '
              f'tile 输入最大差 {tdiff.max()}, 不相等元素占比 {(tdiff > 0).mean():.2e}')
        ok &= diff.max() <= 2 and tdiff.max() <= 1
    print('PASS' if ok else 'FAIL')
    raise SystemExit(0 if ok else 1)
