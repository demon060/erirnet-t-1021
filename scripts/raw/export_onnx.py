"""导出 ONNX(固定 tile 形状)+ 生成 PTQ 校准集。
用法: python scripts/raw/export_onnx.py options/train/NAFNetTiny/raw_tiny.yml ckpt_final.pth
输出: raw_nafnet_tiny.onnx, calib_tiles.npy([N,5,T,T] float32,已在部署 int8 网格上)
量化参数(工具链里要固定,不要自动统计): 输入 scale=1/160, zp=-80;输出 scale=1/16, zp=0。"""
import sys, yaml, numpy as np, torch
import _common
from RawNAFNetTiny_arch import RawNAFNetTiny
from NAFNetTiny_arch import fold_beta_gamma
from raw_synth_dataset import RawSynthDataset

cfg = yaml.safe_load(open(sys.argv[1]))
net = RawNAFNetTiny(**cfg['network'])
net.load_state_dict(torch.load(sys.argv[2], map_location='cpu'))
net.eval()
fold_beta_gamma(net)
T = cfg['infer']['core'] + 2 * cfg['infer']['halo']
assert T % net.pad_mult == 0
torch.onnx.export(net, torch.zeros(1, 5, T, T), 'raw_nafnet_tiny.onnx', opset_version=13,
                  input_names=['in'], output_names=['res'])
d = cfg['data']
ds = RawSynthDataset(d['val_glob'], _common.load_noise_table(d), T, length=400, fixed=True)
np.save('calib_tiles.npy', np.stack([ds[i][0].numpy() for i in range(len(ds))]))
print('exported; tile =', T)
