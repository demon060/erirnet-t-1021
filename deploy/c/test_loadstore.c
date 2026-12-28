/* PC 上对拍:用"常数残差"桩网络跑整帧,输出交给 scripts/raw/verify_c.py 与 Python 参考比较。
 * 用法: ./test_loadstore W H a b bl wl res_q8 outdir
 * 生成 outdir/frame.u16(输入)、outdir/out.u16(输出)、outdir/tile_1_1.i8(第 (1,1) 个 tile 的网络输入) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "nafnet_raw_io.h"

static int8_t g_stub_res = 0;
void nafnet_invoke(const int8_t *in, int8_t *res, uint8_t *arena) {
    (void)in; (void)arena;
    memset(res, g_stub_res, 4 * NAF_TILE * NAF_TILE);
}

static naf_gat_t gat;
static int8_t in_buf[5 * NAF_TILE * NAF_TILE], res_buf[4 * NAF_TILE * NAF_TILE];

int main(int argc, char **argv) {
    if (argc < 9) { fprintf(stderr, "usage\n"); return 2; }
    int W = atoi(argv[1]), H = atoi(argv[2]);
    float a = atof(argv[3]), b = atof(argv[4]);
    int bl = atoi(argv[5]), wl = atoi(argv[6]);
    g_stub_res = (int8_t)atoi(argv[7]);
    const char *dir = argv[8];
    int blv[4] = {bl, bl, bl, bl};
    uint16_t *raw = malloc(W * H * 2), *dst = calloc(W * H, 2);
    srand(1234);
    for (int i = 0; i < W * H; i++) {                     /* 含少量低于黑电平 30 码以内的值 */
        int v = bl - 30 + rand() % (4000 - bl + 30);
        raw[i] = (uint16_t)v;
    }
    char p[512];
    snprintf(p, sizeof p, "%s/frame.u16", dir); FILE *f = fopen(p, "wb"); fwrite(raw, 2, W * H, f); fclose(f);

    naf_run_frame(&gat, raw, dst, W, H, a, b, blv, wl, in_buf, res_buf, NULL);

    snprintf(p, sizeof p, "%s/out.u16", dir); f = fopen(p, "wb"); fwrite(dst, 2, W * H, f); fclose(f);
    naf_load_tile(&gat, raw, W, H / 2, W / 2, 1 * NAF_CORE, 1 * NAF_CORE, in_buf);
    snprintf(p, sizeof p, "%s/tile_1_1.i8", dir); f = fopen(p, "wb"); fwrite(in_buf, 1, sizeof in_buf, f); fclose(f);
    printf("ok sizeof(naf_gat_t)=%zu bytes\n", sizeof(naf_gat_t));
    return 0;
}
