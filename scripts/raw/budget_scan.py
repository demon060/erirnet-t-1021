"""参数扫描:给定 width / middle / core / halo,估算感受野、所需 halo、内存与每帧计算量。
用法: python scripts/raw/budget_scan.py [--W 1920 --H 1080 --fps 30]
内存是粗估(激活峰值 ≈ 4*width*T^2 字节),一切以工具链报告为准。"""
import argparse, itertools, math, re, os


def load_rf():
    p = os.path.join(os.path.dirname(__file__), '..', '..', 'basicsr', 'models', 'archs', 'RawNAFNetTiny_arch.py')
    s = open(p).read()
    ns = {}
    exec(s[s.index('def receptive_field'):s.index('class RawNAFNetTiny')], ns)
    return ns['receptive_field']


def macs_per_pixel(width, enc, mid, dec, cin=5, cout=4):
    """packed 每像素 MAC(1x1 + dw3x3 + 下/上采样 + 首尾 3x3)。"""
    def blk(c):
        return c * 2 * c + 2 * c * 9 + c * c + c * 2 * c + c * c
    m, scale, c = cin * width * 9, 1.0, width
    for n in enc:
        m += scale * n * blk(c)
        m += scale / 4 * (c * 2 * c * 4)
        c *= 2; scale /= 4
    m += scale * mid * blk(c)
    for n in dec:
        m += scale * (c * 2 * c)                 # 1x1 升通道(PixelShuffle 前)
        c //= 2; scale *= 4
        m += scale * n * blk(c)
    m += width * cout * 9
    return m


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--W', type=int, default=1920); ap.add_argument('--H', type=int, default=1080)
    ap.add_argument('--fps', type=float, default=30)
    A = ap.parse_args()
    rf = load_rf()
    h, w = A.H // 2, A.W // 2
    print(f'{"w":>3} {"mid":>3} {"core":>4} {"halo":>4} {"ok":>3} {"T":>4} {"redund":>6} {"act(KB)":>8} {"GMAC/帧":>8} {"TMAC/s":>7}')
    for width, mid, core, halo in itertools.product([12, 16], [1, 2], [32, 48, 64], [12, 16, 20]):
        r = rf((1, 1), mid, (1, 1))
        need = int(math.ceil(((r - 1) / 2) / 4) * 4)
        T = core + 2 * halo
        n_t = math.ceil(h / core) * math.ceil(w / core)
        gmac = macs_per_pixel(width, (1, 1), mid, (1, 1)) * T * T * n_t / 1e9
        act = 4 * width * T * T / 1024
        print(f'{width:>3} {mid:>3} {core:>4} {halo:>4} {"是" if halo >= need else "否":>3} {T:>4} {(T / core) ** 2:>6.2f} '
              f'{act:>8.0f} {gmac:>8.1f} {gmac * A.fps / 1000:>7.2f}')
    print('ok=是:halo 达到严格等价所需值;否:靠实测误差决定是否接受。')
