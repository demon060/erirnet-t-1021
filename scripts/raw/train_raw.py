"""RGGB RAW 去噪训练(独立脚本,不走 BasicSR 的 train.py)。
用法: python scripts/raw/train_raw.py options/train/NAFNetTiny/raw_tiny.yml
合成预训练 / 真实数据微调 / 为 QAT 做浮点准备,都用同一脚本:改 yml 里的 data、lr、resume 即可。"""
import sys, yaml, numpy as np, torch
from torch.utils.data import DataLoader
import _common
from RawNAFNetTiny_arch import RawNAFNetTiny
from raw_synth_dataset import RawSynthDataset
from raw_pair_dataset import RawPairDataset, MixDataset
from raw_utils import GAT


def fq_res(r):
    """残差输出按部署 int8 网格量化:范围 [-8, 7.94]σ,步长 1/16σ(直通估计)。"""
    r = r.clamp(-8, 127 / 16)
    return r + (torch.round(r * 16) / 16 - r).detach()


@torch.no_grad()
def validate(net, va, dev):
    net.eval()
    mse_lin, mse_g = 0.0, 0.0
    for i in range(len(va)):
        net_in, g_in, g_gt, sig, ab, clean = va[i]
        r = fq_res(net(net_in[None].to(dev))).cpu()[0]
        g_hat = (g_in + sig * r).numpy()
        x_hat = GAT(*ab.tolist()).inv(g_hat)
        mse_lin += ((np.clip(x_hat, 0, 1) - clean.numpy()) ** 2).mean()
        mse_g += (((g_hat - g_gt.numpy()) / sig.item()) ** 2).mean()   # 以 σ 为单位
    net.train()
    n = len(va)
    return -10 * np.log10(mse_lin / n), float(np.sqrt(mse_g / n))


def main():
    cfg = yaml.safe_load(open(sys.argv[1]))
    d, t = cfg['data'], cfg['train']
    table = _common.load_noise_table(d)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    train_ds = RawSynthDataset(d['train_glob'], table, d['patch'])
    if d.get('pair_train_glob'):                       # 真实噪声对与合成数据混合(微调阶段)
        train_ds = MixDataset(train_ds, RawPairDataset(d['pair_train_glob'], d['patch']), d.get('pair_mix', 0.5))
    tr = DataLoader(train_ds, batch_size=t['batch'], num_workers=t.get('num_workers', 8), drop_last=True)
    va = RawSynthDataset(d['val_glob'], table, 128, length=200, fixed=True)
    va_pair = RawPairDataset(d['pair_val_glob'], 128, length=200, fixed=True) if d.get('pair_val_glob') else None
    net = RawNAFNetTiny(**cfg['network']).to(dev)
    if t.get('resume'):
        net.load_state_dict(torch.load(t['resume'], map_location=dev))
    opt = torch.optim.AdamW(net.parameters(), lr=t['lr'], betas=(0.9, 0.9), weight_decay=0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, t['total_iter'], eta_min=1e-7)
    step = 0
    while step < t['total_iter']:
        for net_in, g_in, g_gt, sig, _, _ in tr:
            net_in, g_in, g_gt, sig = net_in.to(dev), g_in.to(dev), g_gt.to(dev), sig.to(dev)
            s4 = sig.view(-1, 1, 1, 1)
            pred = g_in + s4 * fq_res(net(net_in))               # 与部署公式一致
            loss = ((pred - g_gt).abs() / s4).mean()             # 以 σ 为单位,各增益等权
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), t['clip'])
            opt.step()
            sched.step()
            step += 1
            if step % 100 == 0:
                print(step, f'{loss.item():.4f}', flush=True)
            if step % t['val_freq'] == 0:
                psnr, gerr = validate(net, va, dev)
                print(f'[val] step {step}: linear PSNR {psnr:.2f} dB, g-domain RMSE {gerr:.3f} σ', flush=True)
                if va_pair is not None:
                    psnr, gerr = validate(net, va_pair, dev)
                    print(f'[val-real] step {step}: linear PSNR {psnr:.2f} dB, g-domain RMSE {gerr:.3f} σ', flush=True)
                torch.save(net.state_dict(), f'ckpt_{step}.pth')
            if step >= t['total_iter']:
                break
    torch.save(net.state_dict(), 'ckpt_final.pth')


if __name__ == '__main__':
    main()
