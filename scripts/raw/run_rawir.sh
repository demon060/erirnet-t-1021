#!/usr/bin/env bash
# 使用 NTIRE 2025 rawir 数据集(HuggingFace: marcosv/rawir)训练 ERIRNet。在 NAFNet 仓库根目录运行。
# 以下大部分步骤需要你根据 inspect / report 的输出人工确认后再继续,所以不建议无人值守地整体运行。
set -e

# 解释器:优先用环境变量 PYTHON,其次 python3,最后 python(Ubuntu 默认只有 python3)
PY=${PYTHON:-$(command -v python3 || command -v python || true)}
[ -n "$PY" ] || { echo "找不到 python3/python,请先安装,或用 PYTHON=/path/to/python 指定"; exit 1; }
CFG=options/train/NAFNetTiny/erirnet_t_rawir.yml
ROOT=datasets/rawir/raw
LISTS=datasets/rawir/lists

# 1. 取得数据(二选一)
#    A) 已经手动下载了 zip(例如 vivo-x90.zip、iphonex-samsungs9.zip):放到 datasets/rawir/zips/ 后解压
mkdir -p datasets/rawir/zips
#    mv ~/Downloads/vivo-x90.zip ~/Downloads/iphonex-samsungs9.zip datasets/rawir/zips/      # 按你的实际位置
"$PY" scripts/raw/rawir_tools.py extract datasets/rawir/zips/*.zip --out $ROOT
#    B) 用脚本下载(需要 pip install huggingface_hub;只下指定文件):
#    "$PY" scripts/raw/rawir_tools.py download datasets/rawir/zips --include vivo-x90.zip
#    "$PY" scripts/raw/rawir_tools.py extract datasets/rawir/zips/vivo-x90.zip --out $ROOT

# 2. 核对格式:形状/范围/通道均值(绿色应最亮)/元数据键/ISO
"$PY" scripts/raw/rawir_tools.py inspect $ROOT --n 8
#    目检颜色与 Bayer 相位(取任意一个 npy):
#    "$PY" scripts/raw/viz_raw.py check.png --max-val=4095 $ROOT/<设备目录>/0_3.npy

# 3. 看噪声/亮度分布,再决定过滤阈值
"$PY" scripts/raw/rawir_tools.py report $ROOT

# 4. 划分并过滤:论文训练集只用低 ISO(<=400);--max-sigma 的数值从上一步的分位数里选,不要照抄
"$PY" scripts/raw/rawir_tools.py split $ROOT --out $LISTS --max-iso 400 --max-sigma 0.004 --min-mean 0.02 --max-mean 0.9 --max-sat 0.01
#    若还有别的设备(例如 vivo-x90)想留作未见设备的测试集:在 split 命令后加  --test-dirs vivo

# 5. 三阶段训练(配置里 raw_max: 4095)
"$PY" scripts/raw/erir_train.py $CFG --stage 1
"$PY" scripts/raw/erir_train.py $CFG --stage 2
"$PY" scripts/raw/erir_train.py $CFG --stage 3

# 6. 评估(报告 Table 2 的协议)
"$PY" scripts/raw/erir_eval.py $CFG --ckpt erir_tiny_stage3_best.pth --glob $LISTS/test.txt
