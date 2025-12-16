from __future__ import annotations

import math
from functools import lru_cache
from typing import Tuple

import torch
import torch.nn.functional as F


def psnr(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-10) -> float:
    mse = F.mse_loss(x, y).item()
    return 10.0 * math.log10(1.0 / (mse + eps))


def _gaussian_1d(window_size: int, sigma: float, device, dtype) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - (window_size - 1) / 2.0
    g = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
    return g / g.sum()


@lru_cache(maxsize=64)
def _cached_params(window_size: int, sigma: float) -> Tuple[int, float]:
    return window_size, sigma


def _gaussian_window_2d(window_size: int, sigma: float, c: int, device, dtype) -> torch.Tensor:
    _cached_params(window_size, sigma)
    g1 = _gaussian_1d(window_size, sigma, device=device, dtype=dtype)
    g2 = (g1[:, None] * g1[None, :]).contiguous()  # (W, W)
    w = g2[None, None, :, :].repeat(c, 1, 1, 1).contiguous()  # (C,1,W,W)
    return w


def ssim(
    x: torch.Tensor,
    y: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
    k1: float = 0.01,
    k2: float = 0.03,
    eps: float = 1e-12,
) -> float:
    if x.ndim != 4 or y.ndim != 4:
        raise ValueError("ssim expects NCHW tensors")
    if x.shape != y.shape:
        raise ValueError("ssim expects x and y to have the same shape")

    n, c, h, w = x.shape
    if h < window_size or w < window_size:
        window_size = max(3, min(h, w) | 1)

    window = _gaussian_window_2d(window_size, sigma, c, device=x.device, dtype=x.dtype)
    pad = window_size // 2

    mu_x = F.conv2d(x, window, padding=pad, groups=c)
    mu_y = F.conv2d(y, window, padding=pad, groups=c)

    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x2 = F.conv2d(x * x, window, padding=pad, groups=c) - mu_x2
    sigma_y2 = F.conv2d(y * y, window, padding=pad, groups=c) - mu_y2
    sigma_xy = F.conv2d(x * y, window, padding=pad, groups=c) - mu_xy

    c1 = (k1 * 1.0) ** 2
    c2 = (k2 * 1.0) ** 2

    num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)

    s = num / (den + eps)  # (N,C,H,W)
    return s.mean().item()
