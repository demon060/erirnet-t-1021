#!/usr/bin/env bash
# ERIRNet-S 复现的完整流程(在 NAFNet 仓库根目录运行,虚拟环境已激活)。数据准备见 run_rawir.sh 的步骤 1~4。
set -e
PY=${PYTHON:-$(command -v python3 || command -v python || true)}
[ -n "$PY" ] || { echo "找不到 python3/python"; exit 1; }
CFG=options/train/NAFNetTiny/erirnet_s_rawir.yml

# 0. 环境与网络自检(需要 torch 与 einops)
"$PY" -m pip install einops
"$PY" scripts/raw/test_models_torch.py                 # 构建/前向/反向/参数量/梯度检查点一致性
"$PY" scripts/raw/erir_profile.py --preset small --size 512 --train-mem          # 学生训练显存

# 1. 阶段 1:ERIRNet-S 用真值监督训练(1000 epoch)             -> erir_small_stage1_best.pth
"$PY" scripts/raw/erir_train.py $CFG --stage 1
# 2. 阶段 2:X-Restormer 教师(2000 epoch;默认 patch 256、micro-batch 1 + 梯度检查点)   -> erir_teacher_stage2_best.pth
"$PY" scripts/raw/erir_train.py $CFG --stage 2
# 3. 阶段 3:蒸馏(学生由阶段 1 权重初始化,教师输出作目标,lr 1e-5,1000 epoch)      -> erir_small_stage3_best.pth
"$PY" scripts/raw/erir_train.py $CFG --stage 3

# 4. 评估(报告 Table 2 协议;S 与教师、阶段 1 与阶段 3 可分别比较)
for ck in erir_small_stage1_best.pth erir_small_stage3_best.pth; do
  "$PY" scripts/raw/erir_eval.py $CFG --model small --ckpt $ck --glob datasets/rawir/lists/test.txt
done
