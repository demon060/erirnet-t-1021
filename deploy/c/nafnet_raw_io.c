#include "nafnet_raw_io.h"
#include <math.h>

static inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
static inline int reflect(int i, int n) { if (i < 0) i = -i; if (i >= n) i = 2 * n - 2 - i; return i; }

void naf_gat_build(naf_gat_t *t, float a, float b, const int bl[4], int wl) {
    t->a = a; t->b = b; t->wl = wl;
    for (int c = 0; c < 4; c++) t->bl[c] = bl[c];
    t->f0 = 2.f / a * sqrtf(0.375f * a * a + b);
    float f1 = 2.f / a * sqrtf(a + 0.375f * a * a + b);
    t->scale = f1 - t->f0;
    t->sigma = 1.f / t->scale;
    t->q_sig = (int8_t)clampi(lroundf(fminf(t->sigma / NAF_SIGMA_REF, 1.f) * NAF_IN_SCALE) + NAF_IN_ZP, -128, 127);
    for (int c = 0; c < NAF_LUT_CH; c++)
        for (int v = 0; v < NAF_LUT_N; v++) {
            float x   = ((float)v - (float)bl[c]) / (float)(wl - bl[c]);
            float arg = a * x + 0.375f * a * a + b;
            if (arg < 1e-12f) arg = 1e-12f;                 /* 与 Python GAT 的钳位一致 */
            float g = (2.f / a * sqrtf(arg) - t->f0) * t->sigma;
            t->lut_g[c][v] = g;
            /* 训练网格 clip(round(g*160), -48, 207) 再减 80 */
            t->lut_q[c][v] = (int8_t)(clampi(lroundf(g * NAF_IN_SCALE), -48, 207) + NAF_IN_ZP);
        }
}

#define LCH(c) ((NAF_LUT_CH == 1) ? 0 : (c))
#define CODE(v) ((v) >= NAF_LUT_N ? NAF_LUT_N - 1 : (v))

void naf_load_tile(const naf_gat_t *t, const uint16_t *raw, int W, int h, int w,
                   int py0, int px0, int8_t *in) {
    for (int ty = 0; ty < NAF_TILE; ty++) {
        int py = reflect(py0 + ty - NAF_HALO, h);
        for (int tx = 0; tx < NAF_TILE; tx++) {
            int px = reflect(px0 + tx - NAF_HALO, w);
            const uint16_t *s = raw + (2 * py) * W + 2 * px;
#ifdef NAF_BAYER_GBRG
            /* Sensor mosaic: G1 B / R G2. Network channel order remains R,G1,G2,B. */
            in[NAF_IN_IDX(0, ty, tx)] = t->lut_q[LCH(0)][CODE(s[W])];       /* R  */
            in[NAF_IN_IDX(1, ty, tx)] = t->lut_q[LCH(1)][CODE(s[0])];       /* G1 */
            in[NAF_IN_IDX(2, ty, tx)] = t->lut_q[LCH(2)][CODE(s[W + 1])];   /* G2 */
            in[NAF_IN_IDX(3, ty, tx)] = t->lut_q[LCH(3)][CODE(s[1])];       /* B  */
#else
            in[NAF_IN_IDX(0, ty, tx)] = t->lut_q[LCH(0)][CODE(s[0])];       /* R  */
            in[NAF_IN_IDX(1, ty, tx)] = t->lut_q[LCH(1)][CODE(s[1])];       /* G1 */
            in[NAF_IN_IDX(2, ty, tx)] = t->lut_q[LCH(2)][CODE(s[W])];       /* G2 */
            in[NAF_IN_IDX(3, ty, tx)] = t->lut_q[LCH(3)][CODE(s[W + 1])];   /* B  */
#endif
            in[NAF_IN_IDX(4, ty, tx)] = t->q_sig;
        }
    }
}

void naf_store_tile(const naf_gat_t *t, const uint16_t *raw, uint16_t *dst, int W, int h, int w,
                    int py0, int px0, const int8_t *res) {
    for (int c = 0; c < 4; c++) {
        float span = (float)(t->wl - t->bl[c]);
        for (int y = 0; y < NAF_CORE; y++) {
            int py = py0 + y;
            if (py >= h) break;
            for (int x = 0; x < NAF_CORE; x++) {
                int px = px0 + x;
                if (px >= w) break;
#ifdef NAF_BAYER_GBRG
                /* Model channels [R,G1,G2,B] mapped back into sensor GBRG mosaic. */
                static const int dy[4] = {1, 0, 1, 0};
                static const int dx[4] = {0, 0, 1, 1};
                int ry = 2 * py + dy[c], rx = 2 * px + dx[c];
#else
                int ry = 2 * py + (c >> 1), rx = 2 * px + (c & 1);
#endif
                int v = raw[ry * W + rx];
                float r = (float)res[NAF_RES_IDX(c, NAF_HALO + y, NAF_HALO + x)] * NAF_RES_STEP;
                float g = t->lut_g[LCH(c)][CODE(v)] + t->sigma * r;
                float hh = 0.5f * t->a * (g * t->scale + t->f0);
                float xl = (hh * hh - 0.375f * t->a * t->a - t->b) / t->a;      /* 逆 GAT */
                float o = xl * span + (float)t->bl[c] + 0.5f;
                if (o < (float)t->bl[c]) o = (float)t->bl[c];                   /* 与 Python 的 clip(.,0,1) 一致 */
                if (o > (float)t->wl) o = (float)t->wl;
                dst[ry * W + rx] = (uint16_t)o;
            }
        }
    }
}

void naf_run_frame(naf_gat_t *t, const uint16_t *raw, uint16_t *dst, int W, int H,
                   float a, float b, const int bl[4], int wl, int8_t *in_buf, int8_t *res_buf, uint8_t *arena) {
    naf_gat_build(t, a, b, bl, wl);
    int h = H / 2, w = W / 2;
    for (int ty = 0; ty < (h + NAF_CORE - 1) / NAF_CORE; ty++)
        for (int tx = 0; tx < (w + NAF_CORE - 1) / NAF_CORE; tx++) {
            naf_load_tile(t, raw, W, h, w, ty * NAF_CORE, tx * NAF_CORE, in_buf);
            nafnet_invoke(in_buf, res_buf, arena);
            naf_store_tile(t, raw, dst, W, h, w, ty * NAF_CORE, tx * NAF_CORE, res_buf);
        }
}
