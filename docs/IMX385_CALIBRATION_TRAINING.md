# IMX385 标定与 ERIRNet 训练流程

目标分支：`imx385-gbrg-1080p20`

## 已确认的数据约定

- 分辨率 1920x1080，Bayer GBRG，原始阵列为 G B / R G。
- 当前评测 RAW 为 little-endian uint16，低 4 bit 全零、高 4 bit 全零；有效 8-bit 值位于 bit[11:4]，即 `raw8 = stored >> 4`。
- 黑帧均值记录为 15 DN（8-bit 域）；脚本默认 black=15，但应先用暗场序列逐通道复核。
- 未进行 BLC、RBscale。
- SHS1 曝光公式：`Texp = Tframe - (SHS1 + 1) * TH`。
- 两个已知点 SHS1=1 -> 39.9 ms，SHS1=1050 -> 2.6 ms。由此估算 TH=35.557 us、Tframe=39.9711 ms。SHS=500/800 的推算曝光约 22.159/11.487 ms；请以传感器实测时序确认。
- Gain 表中的 720/500/450/300 暂时只称 gain_code，不解释为 dB。

## 1. 拉取分支并准备环境

```bash
cd ~/test
git clone -b imx385-gbrg-1080p20 https://github.com/demon060/erirnet-t-1021.git
cd erirnet-t-1021
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

如果已有工作目录：
```bash
cd ~/test/erirnet-t-1021
git fetch origin
git checkout imx385-gbrg-1080p20
git pull --ff-only origin imx385-gbrg-1080p20
```

## 2. 建立采集元数据 CSV

在工程根目录创建 `noise_calibration/imx385_capture_metadata.csv`。folder 必须与 root 下的子目录名一致；曝光时间根据 SHS1 公式填写：

```csv
folder,gain_code,shs,exposure_ms
tp_video2_0.003lux,720,1,39.9
tp_video3_0.01lux,720,1,39.9
tp_video4_0.033lux,500,1,39.9
tp_video5_0.1lux,450,1,39.9
tp_video6_0.33lux,300,500,22.159
tp_video7_1lux,300,800,11.487
tp_video8_3.3lux,300,1050,2.6
```

上述曝光值是基于两个已知点线性反推的估算值。若能从采集程序或 sensor timing 读到真实值，应替换估算值。

## 3. 先检查 RAW 格式和暗场

对代表性文件执行：
```bash
python - <<'PY'
import numpy as np
p='/path/to/one.raw'
x=np.fromfile(p,dtype='<u2')
print('samples',x.size,'min/max',x.min(),x.max())
print('low4 nonzero',np.mean((x&15)!=0),'high4 nonzero',np.mean((x>>12)!=0))
print('effective 8-bit min/max', (x>>4).min(), (x>>4).max())
PY
```

暗场必须与各档位使用相同 gain/exposure 配置，最好每个 gain/exposure 组合采集 200-500 帧。用暗场分别确认四个 Bayer 通道的 black level；如果四通道黑电平不同，应扩展脚本支持 2x2 black-level，而不是强行使用 15。

## 4. 运行噪声标定

假设 RAW 目录包含上述七个文件夹，且每个文件夹有足够多的帧：
```bash
python scripts/raw/imx385_calibrate_repo.py \
  --root /path/to/Techpoint_model_evaluation_dataset_20261228 \
  --metadata-csv noise_calibration/imx385_capture_metadata.csv \
  --output noise_calibration/imx385 \
  --raw-format u8x16 \
  --black-level 15 --white-level 255 \
  --min-frames 32 --bins 16 --min-r2 0.80
```

建议正式标定每个固定配置采集至少 200-500 帧。少于 32 帧的目录会被拒绝；21 帧数据可用于初步探索，但不建议作为最终传感器噪声模型。查看 `noise_measurements.csv`、JSON 中每个通道的拟合范围、R² 和 `rejected_profiles`。不能只看 R²；还要检查信号跨度、饱和率、光源稳定性和暗场偏移。

注意：当前脚本按文件夹逐个拟合四通道，然后将四通道系数几何平均后写入兼容旧 `noise='table'` 的 `gains` 列表。它保留每通道拟合结果用于审计，但训练时仍会把四通道简化为同一组 a/b。若需要真正的 per-channel noise augmentation，应进一步修改 degrader 让 a/b 为四通道向量；本次先不假装已经实现。

## 5. 配置训练使用标定噪声表

复制训练配置：
```bash
cp options/train/NAFNetTiny/erirnet_t.yml options/train/NAFNetTiny/erirnet_t_imx385.yml
```

编辑新配置中的 `data.degrade`：
```yaml
  degrade:
    levels: [1, 2, 3]
    noise: table
    table: ./noise_calibration/imx385/imx385_noise_model.json
    clip: false
```

其余训练参数先保持不变。训练数据仍应是干净的 packed RAW patch，值域 [0,1]，形状 [4,H,W]；验证集按场景隔离，不能将同一视频相邻帧或同一场景 patch 同时放入 train/val。

## 6. 训练与评估

先做配置和数据检查，再运行：
```bash
python scripts/raw/erir_train.py options/train/NAFNetTiny/erirnet_t_imx385.yml --stage 1
python scripts/raw/erir_train.py options/train/NAFNetTiny/erirnet_t_imx385.yml --stage 2
python scripts/raw/erir_train.py options/train/NAFNetTiny/erirnet_t_imx385.yml --stage 3
```

阶段 2 的真实噪声 pair 数据未配置时，按当前脚本会继续使用合成退化数据训练 teacher；不要把这称为真实设备微调。阶段 3 需要阶段 1 和阶段 2 的 best checkpoint。

## 7. 重要限制和下一步

- 当前训练脚本的 `noise='table'` 只随机抽取标量 a/b；不会按 lux、gain_code、exposure_ms 条件采样，也不会区分 R/G1/G2/B。该表是一个初始标定分布，不是完整的条件噪声模型。
- 不同 gain_code / 曝光条件不可仅按 lux 推断。Gain 720/500/450/300 的实际 dB/转换增益曲线仍需从寄存器定义或实测获得。
- 0.003/0.01 lux 当前只有约 42/21 帧（此前统计）；这些数据不足以形成可靠最终时域方差估计。
- LED 平场存在帧间变化时，方差会混入光源闪烁；建议同步监测 LED 输出或先用稳定直流光源复测。
- 训练前先检查 JSON 的 accepted/rejected profiles。若只有少数 profile 被接受，不要盲目启动长时间训练。
