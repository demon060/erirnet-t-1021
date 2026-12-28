# NAFNet-Tiny RGGB RAW 去噪(1MB SRAM,1080P 分块部署)补丁包

把本包内容**按相同目录结构**复制/合并进 NAFNet 仓库根目录(`git clone https://github.com/megvii-research/NAFNet`),
或运行 `bash install.sh /path/to/NAFNet`。不修改仓库中任何已有文件,只新增。

## 文件与落位

| 本包路径(= NAFNet 仓库内路径) | 作用 |
|---|---|
| `basicsr/models/archs/NAFNetTiny_arch.py` | 去 SCA 的 `NAFBlockMCU`、`fold_beta_gamma`、RGB 版 `NAFNetTiny`。NAFNet 的 `archs/__init__.py` 会自动导入 `*_arch.py` |
| `basicsr/models/archs/RawNAFNetTiny_arch.py` | RAW 版网络(5 通道入、4 通道残差出)+ `receptive_field()` |
| `basicsr/utils/raw_utils.py` | pack/unpack、GAT、噪声表插值、保持 RGGB 相位的增广、int8 网格(仅 numpy) |
| `basicsr/utils/raw_infer.py` | 分块推理的 numpy 参考实现(C 代码的金标准)、tile 与整图一致性检查 |
| `basicsr/data/raw_synth_dataset.py` | 泊松-高斯合成噪声数据集(`*_dataset.py` 会被自动导入) |
| `options/train/NAFNetTiny/raw_tiny.yml` | 训练/推理配置 |
| `scripts/raw/calib_noise.py` | 噪声标定,输出 `noise_table.json` |
| `scripts/raw/prep_raw.py` | DNG/ARW 等 RAW → packed RGGB 小块 |
| `scripts/raw/sid_prepare.py` | SID(Sony)准备:`clean` 取长曝光作干净源;`pairs` 构造真实噪声对 |
| `scripts/raw/unprocess_srgb.py` | sRGB(DIV2K/Flickr2K 等)反处理成 packed RGGB RAW,作干净图来源 |
| `scripts/raw/sidd_prepare.py` | SIDD RAW:Bayer 排布识别、DNG NoiseProfile 解析、输出真实噪声对 |
| `basicsr/models/archs/ERIRNetT_arch.py` | ERIRNet-S(图 15)与 ERIRNet-T(图 16)的 NAFNet 网络,tiny/small 预设 |
| `basicsr/utils/erir_degrade.py`、`basicsr/data/erir_dataset.py` | 报告三档退化(level 1/2/3)、三种噪声模型、可接官方 AISP 管线;数据集 |
| `basicsr/utils/raw_metrics.py` | RAW 域 PSNR / SSIM |
| `options/train/NAFNetTiny/erirnet_t.yml` | ERIRNet 三阶段训练配置 |
| `basicsr/models/archs/XRestormer_arch.py` | X-Restormer 官方实现的移植(MIT),ERIRNet-S 的教师 |
| `options/train/NAFNetTiny/erirnet_s_rawir.yml`、`scripts/raw/run_erirnet_s.sh` | ERIRNet-S 三阶段训练配置与命令 |
| `scripts/raw/test_models_torch.py` | 需要 torch 的冒烟测试(T/S/教师的构建、前向、反向、参数量、梯度检查点) |
| `scripts/raw/erir_raw_compare.py` | 用 ERIRNet-T 对 RGGB RAW 降噪并和原图比较(多种 RAW 格式、可同时比较多个权重) |
| `scripts/raw/erir_train.py` | 三阶段训练:学生 → 教师 → 蒸馏;epoch 自动换算迭代数,分档验证 |
| `scripts/raw/erir_eval.py` | 按报告 Table 2 协议评估(level 1/2/3,SSIM / PSNR),并列报告参考分数 |
| `scripts/raw/erir_profile.py` | 实例化后统计参数量 / MAC(多口径)/ 延迟;`--train-mem` 探测训练显存峰值 |
| `scripts/raw/viz_raw.py` | RAW 可视化(去马赛克 + gamma + 色调映射) |
| `scripts/raw/erir_rgb_compare.py`、`denoise_compare_rgb.py` | 用 ERIRNet-T 处理 RGB PNG 并和原图比较(桥接近似);后者是通用的对比/指标/可视化,也可以接 NAFNet 官方 SIDD 降噪 |
| `scripts/raw/run_erir_pipeline.sh` | ERIRNet 复现的完整命令序列 |
| `scripts/raw/rawir_tools.py`、`run_rawir.sh`、`options/train/NAFNetTiny/erirnet_t_rawir.yml` | rawir 数据集(marcosv/rawir)的下载/本地 zip 解压、检查、噪声统计、按场景划分与专用配置 |
| `scripts/raw/erir_infer.py` | 推理(整帧/分块)、ONNX 导出 |
| `scripts/raw/erirnet_count.py` | 参数量/MAC 解析统计与结构搜索 |
| `basicsr/data/raw_pair_dataset.py` | 真实噪声对数据集 + 与合成数据混合 |
| `scripts/raw/train_raw.py` | 训练(预训练 / 微调共用) |
| `scripts/raw/eval_tiled.py` | tile vs 整图一致性、单帧去噪 |
| `scripts/raw/export_onnx.py` | 折叠 β/γ、导出 ONNX、生成 PTQ 校准集 |
| `scripts/raw/budget_scan.py` | 内存 / 算力 / halo 参数扫描 |
| `scripts/raw/test_aug.py`、`verify_c.py` | 单元测试;C 与 Python 对拍 |
| `deploy/c/nafnet_raw_io.[ch]` | C:GAT LUT、取块、写回、整帧调度(`nafnet_invoke` 由工具链提供) |
| `deploy/c/test_loadstore.c`、`Makefile` | PC 上的 C 对拍桩 |
| `docs/RAW_DEPLOY.md` | 完整流程文档 |

## 最短路径

```bash
python scripts/raw/test_aug.py                 # 1. 相位/GAT 单元测试(numpy 即可)
python scripts/raw/verify_c.py                 # 2. C 前后处理 vs Python 对拍(需要 gcc)
python scripts/raw/budget_scan.py              # 3. 选 width/middle/core/halo
python scripts/raw/calib_noise.py calib/ datasets/noise_table.json   # 4. 标定
python scripts/raw/prep_raw.py raw_train/ datasets/raw_patches/train # 5. 数据
python scripts/raw/prep_raw.py raw_val/   datasets/raw_patches/val
python scripts/raw/train_raw.py options/train/NAFNetTiny/raw_tiny.yml        # 6. 训练
python scripts/raw/eval_tiled.py options/train/NAFNetTiny/raw_tiny.yml ckpt_final.pth frame.npy --a 0.004 --b 4e-5
python scripts/raw/export_onnx.py options/train/NAFNetTiny/raw_tiny.yml ckpt_final.pth   # 7. 导出
```

## 验证状态(请先读)

| 部分 | 状态 |
|---|---|
| `raw_utils`(相位增广、GAT 往返、pack/unpack) | **已运行通过**(`test_aug.py`) |
| 分块管线(补边、tile 拼接、halo 与整图一致性) | **已用 numpy 假网络验证**:halo ≥ 算子半径时与整图差为 0,不足时出现差异 |
| C 取块/写回/GAT LUT | **已编译并与 Python 对拍通过**(`verify_c.py`:整帧 ≤1 码值,tile 输入逐元素相等);NHWC、逐通道 LUT 变体已确认可编译 |
| 网络、数据集、训练、评估、导出脚本(依赖 torch) | **未运行**:我的环境没有 torch。语法按 NAFNet 的 torch 环境编写,首次运行可能需要小修,请从 `eval_tiled.py ... none` 开始冒烟 |
| 噪声标定、`prep_raw.py` 的 DNG 读取(依赖 rawpy) | **未用真实数据运行** |
| 量化(QAT/PTQ)与 `nafnet_invoke` | **与芯片工具链相关,本包不含** |

## ERIRNet-T 近似重建的验证状态

| 部分 | 状态 |
|---|---|
| 参数量/MAC 解析统计(small 4.86M / 23.23 GMAC,tiny 0.188M / 6.98 GMAC) | 已运行;small 与报告相差约 2%;但**未与 torch 实例化后的参数量对照**(无 torch) |
| 退化管线(三档 level、模糊核、FFT 卷积、三种噪声模型、外部钩子)、块恰为 patch 时的增广裁剪、PSNR/SSIM、去马赛克、恒等网络评估 | 已运行通过(numpy):与直接卷积对拍,噪声方差与 a·x+b 一致,level 概率与设定一致,恒等网络的评估行等于输入行 |
| 分块推理管线 | 已用 numpy 假网络验证:halo ≥ 算子半径时内部与整帧一致 |
| 网络、数据集、三阶段训练、真实网络推理、ONNX 导出 | **未运行**(无 torch),仅做了语法检查 |
| 结构与论文是否一致 | 拓扑与通道数来自图 15/16;dw/ffn 扩展比、SCA、LayerNorm 为按参数量作的推断;**tiny 的 MAC 与报告不吻合(6.98 G 对 10.98 G),原因未明** |
