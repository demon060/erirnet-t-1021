# IMX385 GBRG RAW 标定与 ERIRNet 训练操作手册

目标仓库：`demon060/erirnet-t-1021`  
目标分支：`imx385-gbrg-1080p20`  
适用数据：1920×1080、GBRG Bayer、16-bit little-endian 容器中的 8-bit 有效数据（左移 4 bit）。

> 本手册区分了已经由数据检查/采集记录确认的事实、根据两个曝光点推算的近似值，以及仍需实测确认的项目。执行训练前请先完成标定检查，不要把示例参数当成已验证的最终传感器模型。

---

## 0. 已知采集条件与数据约定

### 0.1 RAW 格式

对七个照度目录的抽样文件检查结果一致：

- 文件按 little-endian `uint16` 读取。
- `stored & 0xF` 全部为 0。
- `stored >> 12` 全部为 0。
- 有效值为 `raw8 = stored >> 4`，范围为 0～255。
- 即文件存储值满足 `stored = raw8 * 16`。

标定程序参数应使用 `--raw-format u8x16`，**不要使用** `u12lsb`。

### 0.2 Bayer 排列

传感器原始 Bayer 为 GBRG：

```text
G B
R G
```

当前标定代码先裁掉第一行，再按以下顺序打包：

```text
R  G1
G2 B
```

网络通道顺序为 `[R, G1, G2, B]`。裁掉首行后有效高度为 1079，代码再裁成偶数高度进行 2×2 packing。

### 0.3 黑电平

采集记录注明：黑帧图像均值约为 15 DN（8-bit 域），且未进行 BLC、RBscale。因此标定命令暂以 `--black-level 15` 作为初始值。

这不是四通道黑电平已经验证一致的结论。正式标定前，应采集与各 Gain/曝光配置匹配的遮光暗场，分别统计 R/G1/G2/B 的均值、时域方差及行列偏移。若通道黑电平不一致，需要先扩展标定程序支持四通道黑电平，不能简单强制使用同一个 15。

### 0.4 曝光与增益记录

当前采集参数表：

| 照度 | gain_code | SHS | 曝光时间 |
|---:|---:|---:|---:|
| 0.003 lux | 720 | 1 | 39.9 ms |
| 0.01 lux | 720 | 1 | 39.9 ms |
| 0.033 lux | 500 | 1 | 39.9 ms |
| 0.1 lux | 450 | 1 | 39.9 ms |
| 0.33 lux | 300 | 500 | 约 22.159 ms |
| 1 lux | 300 | 800 | 约 11.487 ms |
| 3.3 lux | 300 | 1050 | 2.6 ms |

Datasheet 公式：

```text
Texp = Tframe - (SHS1 + 1) * TH
```

SHS=1 对应 39.9 ms、SHS=1050 对应 2.6 ms 是用户提供的对应点。由这两个点反推得到 TH≈35.557 μs、Tframe≈39.9711 ms，因此 SHS=500/800 的 22.159/11.487 ms 是**推算值**，应尽量用采集软件实测曝光或实际 VMAX/1H 时序确认。

表中 720/500/450/300 只称为 `gain_code`，目前没有足够依据将其解释为 dB 或转换增益。

---

## 1. 更新工程

在 Ubuntu 终端执行：

```bash
cd ~/test/erirnet-t-1021
git fetch origin
git checkout imx385-gbrg-1080p20
git pull --ff-only origin imx385-gbrg-1080p20
git status
git log -5 --oneline
```

如果尚未克隆：

```bash
cd ~/test
git clone -b imx385-gbrg-1080p20 https://github.com/demon060/erirnet-t-1021.git
cd erirnet-t-1021
```

激活已有虚拟环境：

```bash
source .venv/bin/activate
```

首次配置环境时按项目实际依赖安装，例如：

```bash
python -m pip install -r requirements.txt
```

---

## 2. 准备采集元数据

在仓库根目录执行：

```bash
mkdir -p noise_calibration
```

创建 `noise_calibration/imx385_capture_metadata.csv`：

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

注意：

1. `folder` 必须与 RAW 根目录下的实际子目录名一致。
2. 曝光时间应优先填写采集软件实际读数；22.159 ms 和 11.487 ms 目前只是推算值。
3. 该脚本要求 CSV 列名为 `folder,gain_code,shs,exposure_ms`。
4. 不要将 gain_code 当成 dB。

---

## 3. 标定前检查 RAW 和帧数

假设数据目录为：

```text
/home/ubuntu/test/imx385_eva/Techpoint_model_evaluation_dataset_20261228/
├── tp_video2_0.003lux/
├── tp_video3_0.01lux/
├── tp_video4_0.033lux/
├── tp_video5_0.1lux/
├── tp_video6_0.33lux/
├── tp_video7_1lux/
└── tp_video8_3.3lux/
```

检查每个目录的 RAW 数量：

```bash
ROOT=/home/ubuntu/test/imx385_eva/Techpoint_model_evaluation_dataset_20261228
for d in "$ROOT"/tp_video*; do
    [ -d "$d" ] || continue
    printf "%-28s " "$(basename "$d")"
    find "$d" -maxdepth 1 -type f -iname '*.raw' | wc -l
done
```

抽查 RAW 格式：

```bash
python - <<'PY'
import numpy as np
p = "/home/ubuntu/test/imx385_eva/Techpoint_model_evaluation_dataset_20261228/tp_video4_0.033lux/1.raw"
x = np.fromfile(p, dtype="<u2")
print("samples:", x.size)
print("stored min/max:", int(x.min()), int(x.max()))
print("low4 nonzero ratio:", float(np.mean((x & 0xF) != 0)))
print("high4 nonzero ratio:", float(np.mean((x >> 12) != 0)))
y = x >> 4
print("effective 8-bit min/max:", int(y.min()), int(y.max()))
print("effective unique values:", len(np.unique(y)))
PY
```

期望样本数为 1920×1080=2,073,600，低 4 bit 和高 4 bit 非零比例均为 0。

**采集帧数建议：** 每个固定 gain/exposure 条件建议 200～500 帧或更多。此前 0.003 lux 约 42 帧、0.01 lux 约 21 帧，只适合初步检查，不建议作为最终模型依据。当前脚本默认至少 32 帧，因此 21 帧目录会被拒绝。

暗场应在遮光条件下采集，并尽可能覆盖实际使用的 gain/exposure 组合。LED 平场需要检查光源闪烁/帧间亮度变化；逐像素时域方差会把光源波动也计入测量结果。

---

## 4. 运行噪声标定

在仓库根目录运行：

```bash
python scripts/raw/imx385_calibrate_repo.py \
  --root /home/ubuntu/test/imx385_eva/Techpoint_model_evaluation_dataset_20261228 \
  --metadata-csv noise_calibration/imx385_capture_metadata.csv \
  --output noise_calibration/imx385 \
  --width 1920 --height 1080 \
  --raw-format u8x16 \
  --black-level 15 --white-level 255 \
  --min-frames 32 \
  --bins 16 \
  --min-r2 0.80
```

脚本对每个文件夹的帧序列分别计算每个像素的时间均值和样本方差，再按 R/G1/G2/B 通道拟合：

```text
variance_DN2 = a_DN * signal_DN + b_DN2
```

输出：

```text
noise_calibration/imx385/
├── noise_measurements.csv
└── imx385_noise_model.json
```

查看输出：

```bash
python - <<'PY'
import json
p = "noise_calibration/imx385/imx385_noise_model.json"
d = json.load(open(p, encoding="utf-8"))
print("accepted:", len(d.get("accepted_profiles", [])))
print("rejected:", len(d.get("rejected_profiles", [])))
for x in d.get("accepted_profiles", []):
    print("\\n", x["folder"], "gain", x["gain_code"],
          "SHS", x["shs"], "exposure_ms", x["exposure_ms"])
    for ch, f in x["channel_fits"].items():
        print(ch, "a=", f["a_dn"], "b=", f["b_dn2"],
              "R2=", f["r2"],
              "signal=", (f["signal_min_dn"], f["signal_max_dn"]))
for x in d.get("rejected_profiles", []):
    print("REJECT:", x["folder"], x["reason"])
PY
```

判读时不要只看 R²，还要检查：

- 四通道是否都有有效拟合；
- 信号跨度是否足够，是否接近黑电平；
- 是否存在饱和像素；
- 帧数是否充足；
- 平场光源是否稳定；
- 黑电平是否与对应采集配置匹配。

如果某个 profile 被拒绝，先看 JSON 的 `rejected_profiles` 原因，不要直接放宽阈值让它通过。

---

## 5. 将标定噪声接入训练配置

训练脚本读取 YAML 中的 `data.degrade`。可以复制基准配置：

```bash
cp options/train/NAFNetTiny/erirnet_t.yml \
   options/train/NAFNetTiny/erirnet_t_imx385.yml
```

编辑 `options/train/NAFNetTiny/erirnet_t_imx385.yml`，将 `data.degrade` 设置为：

```yaml
  degrade:
    levels: [1, 2, 3]
    noise: table
    table: ./noise_calibration/imx385/imx385_noise_model.json
    clip: false
```

确认 JSON 已经生成且 `gains` 列表非空：

```bash
python - <<'PY'
import json
p = "noise_calibration/imx385/imx385_noise_model.json"
d = json.load(open(p, encoding="utf-8"))
assert d.get("gains"), "noise model gains is empty; do not start training"
print("noise table entries:", len(d["gains"]))
print("first entry:", d["gains"][0])
PY
```

### 重要限制

当前 `basicsr/utils/erir_degrade.py` 的 `noise: table`：

- 从 JSON 的 `gains` 中抽取标量 `a,b`；
- 使用同一组标量参数作用于 packed RAW 的四个通道；
- 不会根据 lux、gain_code、SHS 或 exposure_ms 条件采样；
- 不会使用 JSON 中的 `channel_fits` 做四通道独立噪声增强。

因此这是“把标定结果转成兼容现有训练器的初始噪声参数表”，**不是**完整的 Gain/曝光条件化、per-channel 噪声增强。若目标是精确模拟 IMX385，下一步必须扩展 degrader 和数据采样器，并用实测增益曲线/暗场数据校准。

---

## 6. 准备训练数据

训练输入应是干净的 packed RAW patch：

- 每个样本形状为 `[4,H,W]`；
- 通道顺序为项目约定的 packed Bayer 顺序；
- 数据归一化范围为 `[0,1]`；
- train/val 按场景或原始图像隔离，避免同一场景相邻帧或相邻 patch 泄漏到验证集。

检查配置中的数据路径：

```text
datasets/raw_patches/train/*.npy
datasets/raw_patches/val/*.npy
```

Techpoint 当前这些 RAW 视频是 noisy-only 数据，没有对应 clean ground truth 时，不能直接作为 `ErirSynthDataset` 的 clean 输入。可先用 SID/Sony 或其他干净 RAW 数据制作 clean packed patch，再由 IMX385 噪声表进行在线合成退化。

训练脚本默认 `raw_max=65535`，适用于以 16-bit 满量程编码的归一化输入。若你的 clean patch 实际是 8-bit 0～255、12-bit 0～4095 或已经归一化到 [0,1]，必须核对数据集读取逻辑和 `raw_max`，不能直接套用默认值。

---

## 7. 运行三阶段训练

先检查训练配置中的 train/val glob 能匹配到文件，且噪声 JSON 存在。然后在仓库根目录依次执行：

### Stage 1：学生网络监督训练

```bash
python scripts/raw/erir_train.py \
  options/train/NAFNetTiny/erirnet_t_imx385.yml \
  --stage 1
```

### Stage 2：教师网络训练

```bash
python scripts/raw/erir_train.py \
  options/train/NAFNetTiny/erirnet_t_imx385.yml \
  --stage 2
```

如果 YAML 没有配置 `pair_train_glob`，Stage 2 使用合成退化数据训练 teacher，不是使用 Techpoint 真实 noisy/clean pair 的设备微调。

### Stage 3：学生蒸馏

```bash
python scripts/raw/erir_train.py \
  options/train/NAFNetTiny/erirnet_t_imx385.yml \
  --stage 3
```

Stage 3 需要 YAML 中 `stages.3.init` 指向 Stage 1 学生权重，`stages.3.teacher_ckpt` 指向 Stage 2 teacher 权重。默认配置使用相对路径，训练时请确认权重文件位于当前工作目录或修改成正确路径。

训练脚本会在当前目录输出类似：

```text
erir_tiny_stage1_best.pth
erir_tiny_stage1_last.pth
erir_teacher_stage2_best.pth
erir_teacher_stage2_last.pth
erir_tiny_stage3_best.pth
erir_tiny_stage3_last.pth
```

实际文件名前缀取决于配置中的 student preset 或 `--model` 参数。

---

## 8. 训练前后检查清单

### 标定前

- [ ] 所有 RAW 均确认是 uint16 little-endian 容器中的 8-bit 左移 4 bit。
- [ ] Bayer 确认是 GBRG，packed 顺序为 R/G1/G2/B。
- [ ] 暗场验证四通道黑电平，确认是否可统一用 15 DN。
- [ ] 元数据 CSV 中的目录名、gain_code、SHS、曝光时间准确。
- [ ] SHS=500/800 曝光时间已由采集软件或实测时序核实。
- [ ] 每个固定配置有足够帧数，且光源稳定。

### 标定后

- [ ] `accepted_profiles` 中包含预期的采集配置。
- [ ] 检查 `rejected_profiles` 并理解每个拒绝原因。
- [ ] 四通道的信号跨度、方差曲线和 R² 均合理。
- [ ] JSON 的 `gains` 非空。
- [ ] 确认训练器当前只使用标量 a/b，尚未实现 per-channel / gain-conditioned noise。

### 训练前

- [ ] clean RAW patch 是 packed 4 通道，范围与 `raw_max` 一致。
- [ ] train/val 没有场景或帧泄漏。
- [ ] YAML 指向新生成的噪声 JSON。
- [ ] Stage 1/2 checkpoint 路径与 Stage 3 配置一致。
- [ ] 先运行短程 smoke test，确认 loss、验证指标和 checkpoint 正常，再启动完整训练。

---

## 9. 结果归档与复现

每次标定和训练建议保留：

- 本手册对应的 Git commit；
- 原始采集元数据 CSV；
- 暗场 RAW 与平场 RAW 的采集条件；
- `noise_measurements.csv`；
- `imx385_noise_model.json`；
- 实际训练 YAML；
- Stage 1/2/3 checkpoint；
- 推理脚本参数及原图/降噪图对比。

不要只保存 JSON 系数而丢弃原始帧、曝光和增益记录；否则后续无法追溯噪声模型是否适用于目标工作点。
