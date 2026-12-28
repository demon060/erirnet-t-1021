"""RAW 域评价指标(仅 numpy):PSNR / SSIM。输入为 packed [4,H,W](或任意 [C,H,W]),值域 [0,1]。
挑战报告说明指标在 RAW 域计算,但未给出 SSIM 的窗口等细节;这里用常见设置(11x11 高斯窗,sigma 1.5,K1=0.01,K2=0.03,
valid 区域,逐通道平均),与论文数值做对比时请注意可能有细微差异。"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def psnr(pred, gt, peak=1.0):
    mse = float(np.mean((np.asarray(pred, np.float64) - np.asarray(gt, np.float64)) ** 2))
    return float('inf') if mse == 0 else 10 * np.log10(peak ** 2 / mse)


def _gauss(win=11, sigma=1.5):
    r = np.arange(win) - win // 2
    k = np.exp(-r ** 2 / (2 * sigma ** 2))
    return k / k.sum()


def _filt(x, k):
    """可分离高斯滤波,valid。x: [C,H,W]"""
    x = sliding_window_view(x, len(k), axis=2) @ k           # [C,H,W-w+1]
    x = sliding_window_view(x, len(k), axis=1) @ k           # [C,H-w+1,W-w+1]
    return x


def ssim(pred, gt, data_range=1.0, win=11, sigma=1.5):
    x, y = np.asarray(pred, np.float64), np.asarray(gt, np.float64)
    if x.ndim == 2:
        x, y = x[None], y[None]
    k = _gauss(win, sigma)
    C1, C2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    mx, my = _filt(x, k), _filt(y, k)
    sxx, syy, sxy = _filt(x * x, k) - mx * mx, _filt(y * y, k) - my * my, _filt(x * y, k) - mx * my
    s = ((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx * mx + my * my + C1) * (sxx + syy + C2))
    return float(s.mean())
