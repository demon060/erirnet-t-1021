#!/usr/bin/env bash
# ERIRNet 复现的完整命令序列(在 NAFNet 仓库根目录运行)。每一步的通过标准见 docs/RAW_DEPLOY.md 第 15 节。
set -e

# 解释器:优先用环境变量 PYTHON,其次 python3,最后 python(Ubuntu 默认只有 python3)
PY=${PYTHON:-$(command -v python3 || command -v python || true)}
[ -n "$PY" ] || { echo "找不到 python3/python,请先安装,或用 PYTHON=/path/to/python 指定"; exit 1; }
CFG=options/train/NAFNetTiny/erirnet_t.yml
RAW_TRAIN=${RAW_TRAIN:-raw_train}      # 干净 RAW(DNG/ARW 等)目录;训练/验证/测试按场景分开放
RAW_VAL=${RAW_VAL:-raw_val}
RAW_TEST=${RAW_TEST:-raw_test}

# 0. 自检(无需 torch / GPU)
"$PY" scripts/raw/test_aug.py && "$PY" scripts/raw/test_erir_logic.py
"$PY" scripts/raw/erirnet_count.py                    # 解析统计:参数量与 MAC
# 需要 torch:"$PY" scripts/raw/erir_profile.py --preset tiny --bench

# 1. 数据:非重叠 512x512x4 packed 块(报告的做法)
"$PY" scripts/raw/prep_raw.py "$RAW_TRAIN" datasets/raw_patches/train 512
"$PY" scripts/raw/prep_raw.py "$RAW_VAL"   datasets/raw_patches/val   512
"$PY" scripts/raw/prep_raw.py "$RAW_TEST"  datasets/raw_patches/test  512

# 2. 三阶段训练
"$PY" scripts/raw/erir_train.py $CFG --stage 1                       # 学生,真值监督
"$PY" scripts/raw/erir_train.py $CFG --stage 2                       # 教师(默认 small 预设;可接 X-Restormer)
"$PY" scripts/raw/erir_train.py $CFG --stage 3                       # 蒸馏

# 3. 评估(报告 Table 2 的协议:RAW 域 SSIM/PSNR,level 1/2/3)
"$PY" scripts/raw/erir_eval.py $CFG --ckpt erir_tiny_stage3_best.pth --glob "datasets/raw_patches/test/*.npy"

# 4. 导出 ONNX(固定输入尺寸)
"$PY" scripts/raw/erir_infer.py --ckpt erir_tiny_stage3_best.pth --preset tiny --export-onnx erirnet_t.onnx --onnx-size 512
