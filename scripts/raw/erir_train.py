"""ERIRNet 复现的三阶段训练(依据 NTIRE 2025 RAW Image Restoration 挑战报告 5.1 节、图 14、Table 9)。

  阶段 1: 学生网络(ERIRNet-T 或 -S)用真值监督训练        L1, Adam(0.5,0.999), lr 1e-4, 1000 epoch
  阶段 2: 教师网络训练,并可用真实噪声对做逐设备微调        L1, 2000 epoch
  阶段 3: 学生从阶段 1 权重初始化,以教师输出为目标做蒸馏    lr 1e-5, 1000 epoch

用法(在仓库根目录):
  python scripts/raw/erir_train.py options/train/NAFNetTiny/erirnet_t.yml --stage 1
  python scripts/raw/erir_train.py options/train/NAFNetTiny/erirnet_t.yml --stage 2
  python scripts/raw/erir_train.py options/train/NAFNetTiny/erirnet_t.yml --stage 3
  想训 ERIRNet-S:--model small(学生换成 small 预设,输出文件名带 small)。

epoch 的换算:训练集 N 个 512x512x4 块、batch 16 时,1 epoch = N//16 次迭代(报告的训练集有 2139 块,约 133 次/epoch)。
yml 里写 epochs 即按此换算;写 iters 则直接用迭代数。

与报告的差异(请知悉):
  * 报告的教师是 X-Restormer,本包不含其实现。默认教师是 ERIRNet small 预设;要用 X-Restormer,
    在 yml 的 teacher.external 写 "模块路径:类名"(4 通道入/出、输入输出同尺寸)。
  * MultiStepLR 的里程碑与衰减系数报告未给出,取总迭代的 50%/75%/90%、gamma=0.5(我的假设)。
  * 训练时各退化档的混合比例报告未给出,默认 level 1/2/3 均匀采样(可在 data.degrade.levels 调整)。
这些脚本依赖 torch,我的环境没有 torch,尚未运行过。
"""
import argparse, importlib, math, yaml, numpy as np, torch
from torch.utils.data import DataLoader
import _common
from ERIRNetT_arch import build_erirnet
from erir_dataset import ErirSynthDataset, ErirPairDataset, ErirMixDataset
from erir_degrade import make_degrader
from raw_metrics import psnr


def build_model(spec, dev):
    if spec.get('external'):
        mod, cls = spec['external'].split(':')
        net = getattr(importlib.import_module(mod), cls)(**spec.get('kwargs', {}))
    else:
        net = build_erirnet(spec.get('preset', 'tiny'), **spec.get('overrides', {}))
    return net.to(dev)


@torch.no_grad()
def validate(net, ds, dev):
    """RAW 域 PSNR(输出裁到 [0,1],峰值 1)。"""
    net.eval()
    vals = []
    for i in range(len(ds)):
        x, y = ds[i]
        p = net(x[None].to(dev)).clamp(0, 1).cpu()[0].numpy()
        vals.append(psnr(p, y.numpy()))
    net.train()
    return float(np.mean(vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cfg')
    ap.add_argument('--stage', type=int, required=True, choices=[1, 2, 3])
    ap.add_argument('--model', default=None, help="学生预设:tiny(默认,取 yml 的 student)或 small")
    A = ap.parse_args()
    cfg = yaml.safe_load(open(A.cfg))
    d, st = cfg['data'], cfg['stages'][A.stage]
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    patch = st.get('patch', d.get('patch', 512))          # 每个阶段可单独指定(教师显存大,常用更小的 patch)
    tag = A.model or cfg['student'].get('preset', 'tiny')
    student_spec = dict(cfg['student'], preset=A.model) if A.model else cfg['student']

    degr = make_degrader(d.get('degrade', {}))
    raw_max = d.get('raw_max', 65535)           # prep_raw.py 输出 65535;rawir 数据集 4095
    train_ds = ErirSynthDataset(d['train_glob'], patch, degrader=degr, max_val=raw_max)
    if A.stage == 2 and d.get('pair_train_glob'):                 # 教师逐设备微调:合成 + 真实对混合
        train_ds = ErirMixDataset(train_ds, ErirPairDataset(d['pair_train_glob'], patch), d.get('pair_mix', 0.5))
    iters = st.get('iters') or int(st['epochs']) * max(1, len(train_ds.files) // st['batch'])
    print(f'[stage {A.stage}] 训练块 {len(train_ds.files)} 个,总迭代 {iters}')
    accum = int(st.get('accum', 1))                   # 梯度累积:每步用 batch//accum 的小批,累积 accum 次再更新,数学上等价于 batch
    assert st['batch'] % accum == 0, 'batch 必须能被 accum 整除'
    micro = st['batch'] // accum
    use_amp = st.get('amp') == 'bf16' and dev == 'cuda'
    print(f'有效 batch {st["batch"]} = 小批 {micro} x 累积 {accum};patch {patch};bf16 {use_amp};梯度检查点 '
          f'{bool(cfg["student"].get("overrides", {}).get("use_checkpoint"))}')
    loader = DataLoader(train_ds, batch_size=micro, num_workers=st.get('num_workers', 8), drop_last=True)

    # 分档验证(报告 Table 2 的 level 1/2/3);固定种子
    vp = d.get('val_patch', 256)
    base = {k: v for k, v in d.get('degrade', {}).items() if k != 'levels'}
    vals = {L: ErirSynthDataset(d['val_glob'], vp, length=d.get('val_n', 50), fixed=True,
                                degrader=make_degrader(dict(base, levels=[L])), level=L, max_val=raw_max) for L in (1, 2, 3)} \
        if not d.get('degrade', {}).get('external') else \
        {0: ErirSynthDataset(d['val_glob'], vp, length=d.get('val_n', 50), fixed=True, degrader=degr, max_val=raw_max)}

    teacher = None
    net = build_model(student_spec if A.stage in (1, 3) else cfg['teacher'], dev)
    if A.stage == 3:
        if st.get('init'):
            net.load_state_dict(torch.load(st['init'].format(tag=tag), map_location=dev))      # 阶段 1 权重
        teacher = build_model(cfg['teacher'], dev)
        teacher.load_state_dict(torch.load(st['teacher_ckpt'], map_location=dev))
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad = False
    elif st.get('init'):
        net.load_state_dict(torch.load(st['init'], map_location=dev))
    n_par = sum(p.numel() for p in net.parameters())
    print(f'模型 {tag if A.stage != 2 else "teacher"}: {n_par / 1e6:.3f}M 参数'
          + ('  (效率赛道上限 0.2M)' if (A.stage != 2 and tag == 'tiny') else ''))

    opt = torch.optim.Adam(net.parameters(), lr=st['lr'], betas=(0.5, 0.999))
    ms = [int(iters * f) for f in st.get('milestones', [0.5, 0.75, 0.9])]
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, ms, gamma=st.get('gamma', 0.5))
    gt_w = st.get('gt_weight', 0.0)                                 # 阶段 3 的真值项权重;报告为 0(只用教师输出)
    val_freq = st.get('val_freq') or max(1, iters // 20)
    name = f'erir_{"teacher" if A.stage == 2 else tag}_stage{A.stage}'
    step, micro_step, best = 0, 0, -1e9
    opt.zero_grad(set_to_none=True)
    while step < iters:
        for noisy, clean in loader:
            noisy, clean = noisy.to(dev), clean.to(dev)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
                pred = net(noisy)
                if A.stage == 3:
                    with torch.no_grad():
                        target = teacher(noisy)
            pred = pred.float()                                      # 损失一律用 fp32 计算
            if A.stage == 3:
                loss = (pred - target.float()).abs().mean()
                if gt_w > 0:
                    loss = loss + gt_w * (pred - clean).abs().mean()
            else:
                loss = (pred - clean).abs().mean()
            (loss / accum).backward()
            micro_step += 1
            if micro_step % accum:
                continue
            if st.get('clip'):
                torch.nn.utils.clip_grad_norm_(net.parameters(), st['clip'])
            opt.step()
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            if step == 1 and dev == 'cuda':
                print(f'第 1 次更新后显存峰值 {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB(总 {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB)', flush=True)
            if step % 100 == 0:
                print(f'[stage {A.stage}] {step}/{iters} loss {loss.item():.6f} lr {sched.get_last_lr()[0]:.2e}', flush=True)
            if step % val_freq == 0 or step == iters:
                res = {L: validate(net, v, dev) for L, v in vals.items()}
                print('[val] step %d: ' % step + ', '.join(f'level{L} {p:.2f} dB' for L, p in res.items()), flush=True)
                torch.save(net.state_dict(), f'{name}_last.pth')
                score = float(np.mean(list(res.values())))
                if score > best:
                    best = score
                    torch.save(net.state_dict(), f'{name}_best.pth')
            if step >= iters:
                break


if __name__ == '__main__':
    main()
