/* RGGB RAW 去噪:前后处理(取块 / GAT 查表 / 写回 / 逆 GAT)。与 basicsr/utils/raw_infer.py 逐步对应。
 * 网络本体 nafnet_invoke() 由工具链生成(TFLM / Cube.AI / Vela / 厂商 NPU),这里只声明接口。
 *
 * 布局:默认 CHW。多数 NPU 用 NHWC:编译时加 -DNAF_NHWC。
 * 黑电平逐通道不同:加 -DNAF_LUT_CH=4(LUT 占用 4 倍)。
 * 位深:默认 12bit(LUT 4096 项)。其它位深改 NAF_LUT_N,或改成"右移后查表"。
 * IMX385 GBRG:编译时加 -DNAF_BAYER_GBRG。传感器像素按 GBRG 读取,
 * 但网络通道仍为 RGGB canonical [R,G1,G2,B];bl[4] 也按网络通道顺序传入。 */
#ifndef NAFNET_RAW_IO_H
#define NAFNET_RAW_IO_H
#include <stdint.h>

#ifndef NAF_CORE
#define NAF_CORE 48
#endif
#ifndef NAF_HALO
#define NAF_HALO 16
#endif
#define NAF_TILE (NAF_CORE + 2 * NAF_HALO)       /* 必须是 4 的倍数 */
#ifndef NAF_LUT_N
#define NAF_LUT_N 4096
#endif
#ifndef NAF_LUT_CH
#define NAF_LUT_CH 1
#endif

#define NAF_IN_SCALE 160.0f
#define NAF_IN_ZP    (-80)
#define NAF_RES_STEP (1.0f / 16.0f)
#define NAF_SIGMA_REF 0.1f

#ifdef NAF_NHWC
#define NAF_IN_IDX(c, y, x)  ((((y) * NAF_TILE) + (x)) * 5 + (c))
#define NAF_RES_IDX(c, y, x) ((((y) * NAF_TILE) + (x)) * 4 + (c))
#else
#define NAF_IN_IDX(c, y, x)  (((c) * NAF_TILE + (y)) * NAF_TILE + (x))
#define NAF_RES_IDX(c, y, x) (((c) * NAF_TILE + (y)) * NAF_TILE + (x))
#endif

typedef struct {
    float a, b, f0, scale, sigma;
    int   wl;
    int   bl[4];                                  /* R,G1,G2,B 黑电平(原始码值) */
    int8_t q_sig;                                 /* 噪声水平通道的 int8 值 */
    int8_t lut_q[NAF_LUT_CH][NAF_LUT_N];          /* 原始码值 -> 网络 int8 输入 */
    float  lut_g[NAF_LUT_CH][NAF_LUT_N];          /* 原始码值 -> 高精度 g(用于加回残差) */
} naf_gat_t;

/* 每帧调用一次。a、b 由当前模拟增益在标定表中按 log 插值得到(与训练的 sample_ab 同口径)。 */
void naf_gat_build(naf_gat_t *t, float a, float b, const int bl[4], int wl);

/* raw: uint16 交错 RGGB,行跨度 W(像素)。h=H/2, w=W/2 为 packed 尺寸。
 * (py0,px0): core 区域左上角的 packed 坐标。越界处做 reflect(不重复边缘像素),与 numpy reflect 一致。 */
void naf_load_tile(const naf_gat_t *t, const uint16_t *raw, int W, int h, int w,
                   int py0, int px0, int8_t *in /* 5*TILE*TILE */);

/* 只处理 core 区域:g = lut_g + sigma*res;逆 GAT;还原码值并钳位到 [bl, wl]。 */
void naf_store_tile(const naf_gat_t *t, const uint16_t *raw, uint16_t *dst, int W, int h, int w,
                    int py0, int px0, const int8_t *res /* 4*TILE*TILE */);

/* 由工具链提供:in[5][T][T] int8 -> res[4][T][T] int8(scale 1/16,zp 0)。arena 为激活暂存区。 */
extern void nafnet_invoke(const int8_t *in, int8_t *res, uint8_t *arena);

/* 整帧(单缓冲参考实现;双缓冲/DMA 版本见 docs)。 */
void naf_run_frame(naf_gat_t *t, const uint16_t *raw, uint16_t *dst, int W, int H,
                   float a, float b, const int bl[4], int wl, int8_t *in_buf, int8_t *res_buf, uint8_t *arena);
#endif
