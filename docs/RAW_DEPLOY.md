# NAFNet-Tiny RGGB RAW 去噪:1MB SRAM、1080P 全流程

本文与补丁包中的代码一一对应。默认配置:`width=16, enc=(1,1), middle=1, dec=(1,1), core=48, halo=16`。

## 0. 相对前几版回答的更正

1. **增广**:此前给出的"packed 域翻转 + 通道互换"是错的——互换后 R 通道里装的是绿色像素。正确做法见 `raw_utils.aug_packed`:还原整幅 RAW → 翻转 → 裁掉首尾各 1 行/列 → 重新 pack;转置只需交换 G1/G2。`test_aug.py` 用"像素值带颜色码"的方式验证了增广后每个通道的颜色不变。
2. **halo 与 middle**:感受野(packed 域)middle=2 时为 36,middle=1 时为 28。严格等价于整图推理需要 halo ≥ 14(取 4 的倍数即 16)。因此默认改为 `middle=1, halo=16`。实际是否需要严格等价,以 `eval_tiled.py` 的实测误差为准。
3. **写回钳位**:输出钳位到 `[黑电平, 白电平]`(与 Python 的 `clip(x,0,1)` 一致),不是 `[0, 白电平]`。
4. **GAT 的固有限制**:sqrt 参数 `a·x + 3a²/8 + b ≤ 0` 的像素(约 `x < -(3a/8 + b/a)`)会被钳位。极暗、读出噪声占主导的场景里,低于黑电平较多的像素会丢失负值信息。训练与部署公式一致,所以不会产生口径差,但暗部有上限。

## 1. 总览

```
需求/ISP 接入点 → 噪声标定 → 数据 → 预算与结构 → 三段训练(合成预训练→真实微调→QAT)
→ 评估(tile 一致性、量化掉点)→ 导出 → C 实现 → 对拍 → 板上联调 → 画质验收
```

每一步都有通过标准,前一步不过不要进入下一步。

## 2. 阶段 A:需求与 ISP 接入点

| 项目 | 要确定的内容 |
|---|---|
| 位深 / 黑电平 | 10/12/14bit;4 个通道黑电平是否相同(不同则 `-DNAF_LUT_CH=4`) |
| 增益范围 | 模拟增益范围,是否有数字增益(决定标定档位) |
| ISP 位置 | 去噪放在 **BLC、坏点校正之后,LSC、白平衡、demosaic 之前** |
| 帧率 | 反推可用 MAC(`budget_scan.py` 的 TMAC/s 列) |
| 数据通路 | 整帧放 DRAM,还是行流式输入 |

如果上游已做 LSC 或数字增益,噪声方差随位置变化,`var = a·x + b` 不再成立。解决办法:把去噪挪到它们之前,或把逐像素噪声图作为输入通道。

## 3. 阶段 B:噪声标定

1. 积分球或虚焦灰卡;关闭 HDR、降噪、自动曝光和白平衡,固定光圈。
2. 每个增益档位(例如 1×、2×、4×、8×、16×)拍 8~10 个亮度档(改曝光时间,最亮约 80% 饱和),每档连拍 ≥50 帧。
3. 把每档序列 BLC、归一化到 [0,1],取单一颜色平面存成 `[N,H,W]` 的 npy:

```
calib/gain_2.0/level_0.npy ... level_9.npy
calib/gain_4.0/...
```
4. 运行:`python scripts/raw/calib_noise.py calib/ datasets/noise_table.json`。
5. 通过标准:每档 R² > 0.98;四个通道的 `(a,b)` 相近,否则分通道标定;合成噪声帧的均值-方差曲线与真实帧重合。

训练和部署共用 `noise_table.json`。部署时用 `raw_utils.interp_ab(gains, ab, 当前增益)` 对 `log(a)`、`log(b)` 插值,与训练的 `sample_ab` 同口径。

## 4. 阶段 C:数据

| 类型 | 来源 | 用途 |
|---|---|---|
| 干净 GT 源 | 自有传感器:静止场景连拍 ≥64 帧平均;或公开 RAW 数据集的低 ISO 图(MIT-Adobe FiveK、SID 等,链接请自行核对) | 合成噪声训练 |
| 真实噪声对 | 自有传感器:同场景单帧(noisy) ↔ 多帧平均(GT) | 微调与验证 |
| 测试集 | 自有传感器:低照度、混合光、高对比、重复条纹、彩色细线 | 最终验收 |

- 采集:三脚架、光源无闪烁;GT 源不要用已降噪或过度压缩的图。
- 训练集与验证集按**场景**划分,放在 `raw_train/`、`raw_val/` 两个目录。
- 预处理:`python scripts/raw/prep_raw.py raw_train/ datasets/raw_patches/train`。流程:逐通道减黑电平 → 按 `(白-黑)` 归一化 → 裁到 R 在左上 → pack 成 4 通道 → 切 256×256 的 uint16 块。
- 转完后抽 20 块做 demosaic 目检,颜色错位说明 Bayer 相位有误。
- 自有传感器的非 DNG RAW:自己读成数组,调用 `prep_raw.normalize_rggb(raw, black, white, pattern)` 与 `save_patches`。

## 5. 阶段 D:结构与预算

运行 `python scripts/raw/budget_scan.py`,默认配置下的估算(粗估,以工具链报告为准):

| width | middle | core | halo | T | 冗余 | 激活峰值 | 计算量 | 30fps 需要 |
|---|---|---|---|---|---|---|---|---|
| 16 | 1 | 48 | 16 | 80 | 2.78 | ~400KB | ~18 GMAC/帧 | ~0.55 TMAC/s |
| 16 | 2 | 48 | 20 | 88 | 3.36 | ~484KB | ~25 GMAC/帧 | ~0.76 TMAC/s |
| 12 | 1 | 48 | 16 | 80 | 2.78 | ~300KB | ~11 GMAC/帧 | ~0.33 TMAC/s |

默认配置的 SRAM 预算(INT8):

| 项目 | 大小 |
|---|---|
| 输入 tile 5×80×80 ×2(双缓冲) | ~64KB |
| 原始 RAW 暂存 160×160×2B ×2(DMA 直接逐行打包可省) | ~102KB |
| GAT LUT(`sizeof(naf_gat_t)`,单通道 LUT) | ~20KB(下一帧提前构建再 +20KB) |
| 残差输出 4×80×80 | ~25KB |
| 激活 arena | ~400KB |
| 权重 | ~100KB(可放 Flash) |
| 栈等 | ~50KB |
| **合计** | **约 770KB,余量约 20%** |

纯 MCU 内核跑不动 ~0.55 TMAC/s,通常需要 NPU。调参顺序:降 middle → 降 width → 减 core → 融合算子。

## 6. 阶段 E:训练

**第 1 段 合成预训练(约 20 万 iter)**:`python scripts/raw/train_raw.py options/train/NAFNetTiny/raw_tiny.yml`。输入为"干净 patch + 随机增益 → 泊松-高斯噪声 → GAT → int8 网格";损失为以 σ 为单位的 L1;AdamW,lr 1e-3 余弦衰减,梯度裁剪 1.0。验证同时输出线性域 PSNR 和 g 域 RMSE(单位 σ);线性域偏重亮部,暗部质量看 g 域。发散时 lr 降到 5e-4,或 `norm: bn`。

**第 2 段 真实数据微调(2~5 万 iter)**:用单帧-多帧平均对与合成数据 1:1 混合,lr 1e-4,`resume` 指向第 1 段权重。真实对的 `(a,b)` 取自该帧增益对应的标定值。需要在 `raw_synth_dataset.py` 旁自行增加读取真实对的数据集类(本包只含合成版)。

**第 3 段 QAT(1~2 万 iter)**:取决于芯片工具链,本包不含。约束:
- 输入固定 scale=1/160、zp=-80;输出固定 scale=1/16、zp=0;输出层范围固定 ±8σ,不要自动统计。
- SimpleGate 的乘法用支持量化的乘法算子;skip 加法两侧共享 scale。
- 已知限制:int8 输入步长固定为 1/160,低增益档 σ 很小时步长相对 σ 偏粗(σ≈0.0035 时约 0.56σ)。低增益画质关键时,让第一层用 int16 输入,或单独选更细的网格。

## 7. 阶段 F:评估(按顺序,前项不过不做后项)

1. `python scripts/raw/eval_tiled.py <yml> <ckpt> frame.npy --a .. --b ..`:tile vs 整图最大差。< 1e-4 为严格等价;不满足看误差是否集中在 tile 边缘,再决定增大 halo(每次 +4)或接受。
2. PC 上模拟 int8 流程,g 域 PSNR 相对浮点下降 ≤ 0.2dB。
3. 分增益、分亮度区间统计线性域与 g 域指标。
4. 主观检查(经简单 ISP 出图):暗部色噪、纹理是否被抹、tile 接缝(放大 4 倍)、高光/饱和区变灰或色偏、斜线/条纹网格伪影。
5. 与现有 ISP 降噪或 BM3D 对比,确认值得部署。

## 8. 阶段 G:导出与量化

```bash
python scripts/raw/export_onnx.py options/train/NAFNetTiny/raw_tiny.yml ckpt_final.pth
# 得到 raw_nafnet_tiny.onnx 与 calib_tiles.npy([N,5,80,80],已在部署网格上)
```

- 导出前自动 `fold_beta_gamma`。
- 工具链按芯片选(TFLite INT8、STM32Cube.AI、Arm Vela、厂商 NPU 工具)。
- 导入后核对工具链报告的 arena 峰值和各层耗时;偏差大通常是融合没生效或有多余拷贝。
- 逐层对拍:第一层 → 每个 block → 整体。误差在哪层放大就查哪层(常见是 SimpleGate 乘法、skip 加法的 scale 不一致)。

## 9. 阶段 H:C 实现(`deploy/c/`)

| 函数 | 职责 |
|---|---|
| `naf_gat_build` | 每帧一次:依据 `(a,b)` 生成 `lut_q`(int8 输入)和 `lut_g`(高精度 g) |
| `naf_load_tile` | 取块、reflect 补边、查 LUT、写 5 通道输入 |
| `nafnet_invoke` | 由工具链提供:`in[5][T][T]` → `res[4][T][T]` |
| `naf_store_tile` | 残差加回、逆 GAT、还原码值、钳位、写回(只处理 core 区) |
| `naf_run_frame` | 单缓冲整帧参考实现 |

编译选项:`-DNAF_NHWC`(NPU 常用布局)、`-DNAF_LUT_CH=4`(逐通道黑电平)、`-DNAF_CORE=..`、`-DNAF_HALO=..`、`-DNAF_LUT_N=..`(非 12bit)。已验证 NHWC 与 4 通道 LUT 变体可编译,但未做 NHWC 数值对拍。

**双缓冲调度**(板上实现,本包未提供):

```
DMA/CPU : [load 0][load 1][load 2]...
NPU     :         [inf 0 ][inf 1 ]...
CPU     :                 [store 0][store 1]...
```

- 2 份输入缓冲、2 份输出缓冲;`load` 的 LUT 查表放到 DMA 回调或另一核。
- 内存布局:权重放 Flash(XIP)或最慢的 SRAM bank;激活 arena 放最快的连续 SRAM;LUT 放 TCM;用链接脚本核对各段占用。
- 无 FPU 的核:`naf_store_tile` 的浮点逆 GAT 改成定点或 LUT。
- 位深 > 12bit:`lut_q` 用右移后的码值查表,`lut_g` 改为直接计算。
- 图像边缘一律 reflect 补边,不要补零。

## 10. 阶段 I:联调顺序

1. Python `denoise_raw` 输出作金标准。
2. `python scripts/raw/verify_c.py`:C 前后处理 vs Python。已通过:整帧差 ≤1 码值,tile 输入逐元素相等,零残差时输出恒等于 `max(输入, 黑电平)`。
3. 把推理库的 x86 版本接到 `nafnet_invoke`,整帧与金标准对比(±1~2 码值,量化网络本身的误差另算)。
4. 上板单 tile 对拍 → 整帧对拍 → 测耗时(单 tile 耗时 × 240 个 tile)。
5. 连续运行数小时,查内存、温度、丢帧。
6. 接入真实 ISP 做全链路画质验收。

## 11. 常见问题

| 现象 | 可能原因 | 处理 |
|---|---|---|
| 颜色偏、网格 | Bayer 相位错、增广破坏相位 | 目检 demosaic,跑 `test_aug.py` |
| tile 接缝 | halo 不够;补边与训练不一致 | 增大 halo,核对 reflect |
| 暗部发灰/变亮 | `b` 标定偏小;逆 GAT 偏置 | 重新标定 |
| 高光变色 | 饱和像素被去噪 | 接近白电平的像素直通(需自行加) |
| 低增益画质不足 | int8 输入网格偏粗 | 见 §6 |
| 量化后掉点大 | SimpleGate/skip 的 scale 不一致 | 逐层对拍 |
| loss 发散 | 无归一化网络对 lr 敏感 | lr 降到 5e-4,或 `norm: bn` |
| 真实数据差、合成好 | 噪声模型与传感器不符 | 重新标定,加真实数据微调 |
| 帧耗时超标 | 冗余计算大 | 减 halo/middle/width |

## 12. 里程碑

| 阶段 | 交付物 | 通过标准 |
|---|---|---|
| 标定 | `noise_table.json` + 散点图 | R² > 0.98 |
| 数据 | packed 小块 + 划分清单 | 目检颜色正确 |
| 设计 | yml + 预算表 | 内存 ≤ 900KB,算力达标 |
| 训练 | 浮点/QAT 权重 | 掉点 ≤ 0.2dB |
| 导出 | 量化模型 + 工具链报告 | arena 与估算一致 |
| 实现 | C 代码 + 对拍脚本 | ±1~2 码值 |
| 验收 | 画质与性能报告 | 满足帧率与主观画质 |

## 13. 附录:用 SID(Sony 子集)训练

见 `scripts/raw/sid_prepare.py`。要点:
- 路线 A(推荐):`clean` 模式取长曝光图作干净源,用你自己传感器的 `(a,b)` 合成噪声,即第 6 节的第 1 段。
- 路线 B:`pairs` 模式构造真实噪声对,只用于验证与微调(第 2 段),且只对 Sony 传感器的噪声有代表性。
- 放大域:`noisy/s` 与长曝光同亮度,噪声参数相应变为 `a' = a/s, b' = b/s²`;GAT 对该缩放不变,但 int8 输入网格要求 `GAT.sigma ≲ 0.1`,更暗的帧用 `--max-sigma` 过滤。

## 14. 附录:没有自有传感器数据时

- **反处理**:`python scripts/raw/unprocess_srgb.py --src DIV2K_train_HR --dst datasets/raw_patches/train`。流程:逆色调曲线 → 逆 gamma → 随机色彩矩阵 → 除以随机白平衡增益 → 随机亮度缩放 → RGGB 采样。这是简化实现,常数并非 Brooks 等人的原值;`test_unprocess.py` 验证了值域、Bayer 相位和对平坦图的前向还原(饱和色经随机 CCM 出现负值时按设计钳位为 0)。
- **SIDD(RAW)**:`python scripts/raw/sidd_prepare.py --root <SIDD Raw 目录> --out datasets/sidd_pairs/val`。排布从元数据 `CFAPattern2` 读取,读不到就报错,不猜;`check_pattern` 用相位均值做告警,不能替代 demosaic 目检。噪声参数优先取 DNG `NoiseProfile`(模型 `var = S·x + O`,x 为 [0,1] 归一化值,与本工程的 `(a,b)` 同义),同时用图像对估计一份做交叉检验。估计的 `a` 比 `b` 更准,以 `NoiseProfile` 为准。
- 配置里的 `noise_table` 占位表已换成宽范围的一组(见 yml 注释),只是在没有标定时的替代,拿到传感器后必须用 `calib_noise.py` 的结果替换。

## 15. 附录:ERIRNet-T / -S 复现(依据 NTIRE 2025 RAW Image Restoration 挑战报告,arXiv 2506.02197)

### 15.1 报告里明确写了的内容

| 项目 | 报告内容 |
|---|---|
| 网络 | 以 NAFNet 的 NafBlock 为基础,"窄而深":减小通道宽度、保留层数。S:更窄、编码解码块更少;T:再减块数、FFN 扩展比更小,并用 ConvTranspose 代替 PixelUnshuffle 一类的采样层 |
| 结构图 | 图 15(S):通道 32/64/128/256/512,编码 1/1/1/2,中间 1,解码 2/1/1/1,1×1 卷积加 PixelShuffle 升采样。图 16(T):通道 32/48/64/64,编码 2/2/2,H/8 处中间 2,解码 2/1/1,2×2 下/上采样卷积 |
| 规模(Table 9) | S:4.97M 参数、23.79 GMac、训练 24 小时;T:0.19M 参数、10.98 GMac、训练 26 小时;输入 512×512×4,A100 |
| 效率赛道限制 | 不超过 200K 参数(T 满足) |
| 训练 | Adam(β1=0.5, β2=0.999),L1 损失,batch 16,MultiStepLR;lr:阶段 1 为 1e-4,阶段 3 为 1e-5;三个阶段分别 1000、2000、1000 个 epoch |
| 阶段 | 1:各学生网络用真值监督训练。2:训练教师(X-Restormer),并对每个手机设备微调。3:学生用阶段 1 权重初始化,以教师输出为目标做蒸馏,S 和 T 共用同一教师 |
| 数据 | 训练集 2139 个干净的 512×512×4 packed RGGB 块(三星 Galaxy S9、iPhone X 等多款手机的 DNG,低 ISO(≤400),按黑电平和位深归一化);退化用 BSRAW/AISP 管线在线合成 |
| 测试 | 140 张图,三档退化,指标在 RAW 域计算 |

测试三档退化:level 1 只有噪声(来自真实噪声档案);level 2 噪声和/或模糊,模糊概率 0.3,"0.5 of real noise"(含义不明);level 3 全部有模糊和噪声。

### 15.2 报告 Table 2 的参考分数(SSIM / PSNR,官方测试集)

| | Level 1 | Level 2 | Level 3 |
|---|---|---|---|
| 未处理输入 | 0.953 / 39.56 | 0.931 / 35.30 | 0.907 / 33.03 |
| NAFNet 基线(1.13M,3.99 GMac) | 0.983 / 43.50 | 0.972 / 39.70 | 0.962 / 37.49 |
| ERIRNet-T(效率赛道) | 0.991 / 45.10 | 0.980 / 40.82 | 0.971 / 38.46 |
| ERIRNet-S(通用赛道) | 0.993 / 46.04 | 0.985 / 42.25 | 0.978 / 40.10 |

你自己的测试块、退化管线和 SSIM 窗口都与官方不同,数值只能看趋势,不能与上表逐位对比。

### 15.3 报告没写、我做了假设的地方

| 项目 | 我的做法 |
|---|---|
| NafBlock 的 dw/ffn 扩展比、是否含 SCA、LayerNorm | S:dw=2、ffn=2、无 SCA(参数量 4.86M,与 4.97M 偏差 2.2%;含 SCA 为 5.43M,偏高 9%)。T:dw=1、ffn=1、无 SCA(0.188M,与 0.19M 吻合);保留 LayerNorm |
| T 的 MAC | 我的统计为 6.98 GMAC,报告为 10.98 GMac,差距原因未明。`erir_profile.py` 给出精确 MAC、转置卷积按输出像素计的 MAC,并可调用 ptflops / thop 对照 |
| 退化管线 | 自写的简化版;官方实现在 AISP 仓库,可通过配置 `degrade.external` 接入 |
| 训练时各档混合比例 | level 1/2/3 均匀采样 |
| MultiStepLR 里程碑 | 总迭代的 50%、75%、90%,gamma 0.5 |
| 教师 | 默认用 ERIRNet small 预设,不是 X-Restormer;可通过 `teacher.external` 接入 |
| level 2 的噪声概率 | 噪声总是存在(依据:报告里 level 2 的输入 PSNR 低于 level 1);字面理解可传 `level_probs={2: (0.3, 0.5)}` |

### 15.4 复现流程

`scripts/raw/run_erir_pipeline.sh` 给出完整命令序列,摘要如下:

1. 自检:`test_aug.py`、`test_erir_logic.py`、`erirnet_count.py`;有 torch 时再跑 `erir_profile.py --preset tiny --bench`,确认实例化后的参数量。
2. 数据:`prep_raw.py <原始RAW目录> datasets/raw_patches/train 512`,得到非重叠 512×512×4 块(训练/验证/测试按场景分开)。报告的 RAWIR 数据是挑战官方提供的,我无法确认你能否获得;可替代的数据见 §6 与 §14。
3. 训练:`erir_train.py <yml> --stage 1/2/3`。epoch 按"训练块数 // batch"换算为迭代数:2139 块、batch 16 时约 133 次/epoch,1000 个 epoch 约 13.3 万次迭代。想训 ERIRNet-S 加 `--model small`。
4. 评估:`erir_eval.py <yml> --ckpt <权重> --glob "datasets/raw_patches/test/*.npy"`,按报告协议输出 level 1/2/3 的 SSIM / PSNR,并与上表并列。
5. 目检:`viz_raw.py out.png 输入.npy 复原.npy 干净.npy`(双线性去马赛克、gamma、色调映射,与报告图 21 的做法一致),同时可检查 Bayer 相位。
6. 导出:`erir_infer.py --export-onnx`。网络含 LayerNorm,上 NPU 前需评估量化影响。

### 15.5 与你的预算对比(1080P,60 fps)

| MAC 口径(512×512×4) | 每帧 | 60 fps 吞吐 | 相对你的参考设计(203.7 GMAC/s) |
|---|---|---|---|
| 我的统计 6.98 G | 约 13.8 GMAC | 约 0.83 TMAC/s | 约 4.1 倍 |
| 转置卷积按输出像素计 8.99 G | 约 17.8 GMAC | 约 1.07 TMAC/s | 约 5.3 倍 |
| 报告值 10.98 G | 约 21.7 GMAC | 约 1.30 TMAC/s | 约 6.4 倍 |

## 16. 附录:使用 rawir 数据集(HuggingFace: marcosv/rawir)

### 16.1 数据集卡片给出的信息(我读到的内容)

| 项目 | 内容 |
|---|---|
| 来源 | NTIRE 2025 RAW Image Restoration 挑战数据;设备:iPhoneX、SamsungS9、Samsung21、Google Pixel 7-9、Oppo vivo x90 |
| 大小 / 许可 | 约 11.2GB;卡片标注 MIT(使用前请自行再核对) |
| 格式 | RAW 已统一成 RGGB、已做黑白电平校正;切成 512×512×4 的块;文件名 `{raw_id}_{patch_number}.npy`;元数据 `{raw_id}.pkl`;另有 1024×1024×3 的 sRGB PNG |
| 存储 | uint16;读取时除以 `2**12-1 = 4095`(不是 65535) |
| 内容 | 室内外、昼夜、不同 ISO 与快门,**不都是干净图** |

卡片没有说明:块的形状是 `[h,w,4]` 还是 `[4,h,w]`、四个通道的顺序、pkl 里有哪些键、官方划分。工程里对这些做了自动识别或容错,你需要用 `inspect` 核对。

### 16.2 在工程里怎么用

1. 取得数据。已手动下载 zip 时(例如 `vivo-x90.zip`、`iphonex-samsungs9.zip`),目录这样放:

   ```
   NAFNet/datasets/rawir/
   ├── zips/    放 zip 文件
   ├── raw/     解压结果(脚本生成,每个 zip 一个子目录)
   └── lists/   train.txt / val.txt / test.txt(split 生成)
   ```
   然后 `python scripts/raw/rawir_tools.py extract datasets/rawir/zips/*.zip --out datasets/rawir/raw`(Python 自带 zipfile,不需要 unzip 命令;带路径越界防护,会跳过 `__MACOSX`)。也可以只用 `download datasets/rawir/zips --include vivo-x90.zip` 下载单个文件(需要 `huggingface_hub`,这一步我没有验证)。只用一两个 zip 就能跑通整个流程,不必下载全部设备。
2. 核对:`rawir_tools.py inspect datasets/rawir/raw`。看形状、取值范围(最大值应接近 4095 以内)、通道均值(日光场景下 G1、G2 应高于 R、B)和元数据键。再用 `viz_raw.py check.png --max-val=4095 <某个.npy>` 目检颜色。
3. 过滤:`rawir_tools.py report` 打印噪声水平与亮度的分位数。噪声用两个绿通道之差估计;阈值请根据分位数自己选,不要照抄脚本示例里的数字。
4. 划分:`rawir_tools.py split ... --max-iso 400 --max-sigma <阈值>`。按"设备目录+raw_id"的哈希划分 train/val/test,同一场景的块不会跨集合;输出 `train.txt`、`val.txt`、`test.txt` 列表。找不到 ISO 键时会警告并忽略 `--max-iso`,此时靠噪声过滤。
5. 配置:使用 `options/train/NAFNetTiny/erirnet_t_rawir.yml`(`raw_max: 4095`,数据路径指向列表文件)。数据集类、训练脚本、评估脚本、可视化都已支持 `[h,w,4]` 布局、列表文件和 4095 归一化。
6. 训练与评估:见 `scripts/raw/run_rawir.sh`。

### 16.3 注意事项

- **"干净"并不干净**:手机 RAW 本身带噪声,而且数据集里有高 ISO 场景。论文的训练集只取低 ISO(≤400)、对焦清晰的图。所以要先过滤再当 GT,否则合成的退化会叠在原有噪声上。
- **没有官方划分**:卡片里没有 train/val/test 说明,挑战的官方测试集(140 张)我没有看到。本工具按场景自行划分,评估分数不能与论文 Table 2 逐位对比。
- **噪声估计的前提**:假设通道顺序是 R、G1、G2、B。如果 `inspect` 显示顺序不同,需要先调整通道顺序,否则噪声估计和增广的相位逻辑都会出错。
- **不同设备的 Bayer 排布已被统一成 RGGB**:这是卡片所述;如果目检发现颜色错位,以你的检查为准。
- **用于合成训练还是真实微调**:这些是"近似干净"的手机 RAW,适合做合成退化的干净源;它们没有配对的真实噪声图,不能用于第 2 阶段的真实对微调。

## 17. 附录:训练时 CUDA 显存不足(OOM)

**现象**:RTX 5090(32GB)上 ERIRNet-T 阶段 1、batch 16、整块 512×512 训练,在前向传播的解码器里报 OOM,申请失败的大小是 536,870,912 字节。

**原因**:这个数正好是 batch 16、32 通道、512×512 的一张 float32 特征图(16×32×512×512×4 字节 = 512 MiB)。ERIRNet-T 在全分辨率有 3 个 NafBlock(2 个编码、1 个解码),每个 block 反向传播都要保存许多特征图。原先我写的 LayerNorm 逐步手写(mean、pow、sqrt、乘加),每次调用保存十来张这样的中间张量,所以 32GB 也不够。显存与"batch × 高 × 宽"成正比。

**已做的改动**(都没有在 GPU 上验证,我的环境没有 torch,请以你的实测为准):

1. `LayerNorm2d` 改用融合算子 `F.layer_norm`:数学上相同,权重文件可直接加载,反向传播保存的张量少得多。
2. 训练脚本支持**梯度累积**(`accum`):配置里默认 `accum: 4`,即每次小批 4、累积 4 次再更新,有效 batch 仍是 16。网络没有 BatchNorm,所以数学上与一次 batch 16 等价。
3. 可选**梯度检查点**:在 `student`/`teacher` 下写 `overrides: {use_checkpoint: true}`,训练时每个 NafBlock 反向时重算,显存再大幅下降,速度约慢 30%。
4. 可选 **bf16**:`stages.N.amp: bf16`,激活减半;去噪对数值精度敏感,论文没有用混合精度,建议最后再试。
5. 训练开始时打印第一次更新后的**显存峰值**;`erir_profile.py --train-mem` 可以在训练前对多个 batch 探测峰值。

**建议的顺序**:先直接用新配置(`accum: 4`)重跑;仍然 OOM 就把 `accum` 调到 8 或 16;再不行加 `use_checkpoint`;最后才考虑把 `data.patch` 改成 256(显存约降到 1/4,但与论文的整块 512 输入不同)。也可以设置环境变量 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 减少显存碎片。

## 18. 附录:用 ERIRNet-T 处理 RGB PNG(桥接近似)

ERIRNet 吃的是线性 RGGB RAW,不能直接读 RGB PNG。`scripts/raw/erir_rgb_compare.py` 做了桥接:sRGB 反 gamma → 重新做 RGGB 马赛克 → 整体增益 → 网络 → 回到 RGB。回到 RGB 有两种方式:`residual`(把网络估计的噪声插值后加到原图上,保留细节)和 `full`(对网络输出直接去马赛克)。

**局限**:PNG 已经过相机 ISP,噪声被去马赛克、色彩矩阵、gamma 改变过,负噪声也被截断成 0,与训练时"线性 RAW 上的泊松-高斯噪声"有差距;重新马赛克再去马赛克本身会平滑噪声并损失细节。程序因此同时输出"无网络的桥接基线",网络的贡献要看相对这条基线的额外改善。我用合成的逐像素独立噪声做过逻辑测试:桥接基线本身约带来 2 dB 的改善,`residual` 几乎不降噪,`full` 降得多(但包含桥接的平滑)。真实 PNG 的噪声相关性不同,结果会不同。真正的评估应当用传感器 RAW(`erir_infer.py`)。

**用法**:`python scripts/raw/erir_rgb_compare.py --input low.png --ckpt erir_tiny_stage3_best.pth`;与 stage 1 对比时加 `--ckpt erir_tiny_stage1_best.pth --tag stage1`。

## 19. 附录:ERIRNet-S 复现(含教师 X-Restormer 与三阶段训练)

**网络(图 15)**:`small` 预设,通道 32/64/128/256/512,编码 1/1/1/2,中间 1,解码(深到浅)2/1/1/1,1×1 卷积加 PixelShuffle 升采样,3×3 输出卷积加全局残差。我的统计为 4.86M 参数、23.23 GMAC(512×512×4),报告为 4.97M、23.79 GMac(偏差约 2%,原因未明;图里没有标的 dw/ffn 扩展比、SCA 是按参数量作的推断)。

**教师(X-Restormer)**:`basicsr/models/archs/XRestormer_arch.py` 是官方实现(github.com/Andrew0613/X-Restormer,MIT)的移植版,结构和参数名不变。每个 TransformerBlock 含通道注意力(MDTA)、GDFN、重叠交叉注意力(OCAB)、GDFN。默认取官方文件里 `__main__` 的配置,约 26.0M 参数。改动三处:去掉 basicsr 注册器和 torchstat;输入反射补边到 64 的倍数(窗口 8 加 3 次下采样);新增梯度检查点。报告没有给出 Samsung 教师的具体配置,这是我的假设。依赖 `einops`。

**三阶段训练(`options/train/NAFNetTiny/erirnet_s_rawir.yml`,命令见 `scripts/raw/run_erirnet_s.sh`)**:

| 阶段 | 内容 | 设置 | 输出 |
|---|---|---|---|
| 1 | ERIRNet-S 真值监督 | L1,Adam(0.5, 0.999),lr 1e-4,batch 16,1000 epoch,512×512×4 | `erir_small_stage1_best.pth` |
| 2 | 训练 X-Restormer 教师 | 同上,2000 epoch;默认 patch 256、小批 1(accum 16)加梯度检查点,以适配 32GB 显存 | `erir_teacher_stage2_best.pth` |
| 3 | 蒸馏 | 学生由阶段 1 权重初始化,以教师输出为目标(L1),lr 1e-5,1000 epoch | `erir_small_stage3_best.pth` |

**与报告的差异**:阶段 2 报告里教师对每个手机设备做了微调,这里只在合成退化数据上训练,有真实噪声对时可打开 `pair_train_glob`;教师训练用更小的 patch(报告未说明教师 patch);MultiStepLR 里程碑是假设;教师训练 2000 个 epoch 的代价很高,先用 200 次迭代测速再决定迭代预算。

**自检**:训练前运行 `scripts/raw/test_models_torch.py`,它构建 T、S 和 X-Restormer,做前向和反向,核对实例化参数量与解析公式,并检查梯度检查点不改变输出和梯度。
