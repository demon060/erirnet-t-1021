"""评估:① tile 推理 vs 整图推理(判断 halo 是否够);② 对一帧 RAW 去噪并保存。
用法: python scripts/raw/eval_tiled.py options/train/NAFNetTiny/raw_tiny.yml ckpt_final.pth frame.npy --a 0.004 --b 4e-5
frame.npy: [H,W] 已 BLC+归一化的 RGGB(保留负值)。不给 ckpt 时用随机权重(β/γ 随机化)只测管线。"""
import sys, argparse, yaml, numpy as np, torch
import _common
from RawNAFNetTiny_arch import RawNAFNetTiny, receptive_field
from raw_infer import denoise_raw, tile_vs_whole


def make_net_fn(net):
    net.eval()

    @torch.no_grad()
    def fn(x):
        return net(torch.from_numpy(x)).numpy()
    return fn


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cfg'); ap.add_argument('ckpt'); ap.add_argument('frame')
    ap.add_argument('--a', type=float, required=True); ap.add_argument('--b', type=float, required=True)
    ap.add_argument('--out', default='denoised.npy')
    A = ap.parse_args()
    cfg = yaml.safe_load(open(A.cfg))
    net = RawNAFNetTiny(**cfg['network'])
    if A.ckpt != 'none':
        net.load_state_dict(torch.load(A.ckpt, map_location='cpu'))
    else:
        for m in net.modules():                       # 随机化 β/γ,否则残差分支为 0,测试无意义
            if hasattr(m, 'beta'):
                torch.nn.init.normal_(m.beta, 0, 0.5); torch.nn.init.normal_(m.gamma, 0, 0.5)
    rf = receptive_field(cfg['network']['enc_blk_nums'], cfg['network']['middle_blk_num'], cfg['network']['dec_blk_nums'])
    core, halo = cfg['infer']['core'], cfg['infer']['halo']
    print(f'理论感受野 {rf},严格等价需要 halo >= {(rf - 1) // 2 + 1};当前 halo={halo}')
    raw = np.load(A.frame).astype(np.float32)
    fn = make_net_fn(net)
    print('tile vs 整图 最大差 =', tile_vs_whole(fn, raw, A.a, A.b, core, halo))
    out = denoise_raw(fn, raw, A.a, A.b, core, halo)
    np.save(A.out, out)
    print('saved', A.out)
