from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import torch


@dataclass(frozen=True)
class AugmentCfg:
    exposures: Tuple[float, ...] = (1.0, 0.5, 0.5, 0.5)
    gaussian_sigma: float = 0.01
    poisson_coef: float = 0.0
    poisson_peak: float = 255.0
    clamp: bool = True


def generate_burst_u8(
    gt_u8_chw: torch.Tensor,
    cfg: AugmentCfg = AugmentCfg(),
) -> tuple[torch.Tensor, List[float]]:
    """
    gt_u8_chw: (C,H,W) uint8
    returns:
        frames_u8: (T,C,H,W) uint8
        exposures: list[float] length T
    """
    if gt_u8_chw.dtype != torch.uint8 or gt_u8_chw.ndim != 3:
        raise ValueError("gt_u8_chw must be uint8 CHW")

    device = gt_u8_chw.device
    gt = gt_u8_chw.float().div(255.0)
    exposures = list(cfg.exposures)

    frames = []
    for exp in exposures:
        clean = gt * float(exp)

        noise = 0.0
        if cfg.gaussian_sigma > 0:
            g = torch.randn_like(clean) * float(cfg.gaussian_sigma)
            noise = noise + g

        if cfg.poisson_coef != 0.0:
            lam = (clean.clamp(0.0, 1.0) * float(cfg.poisson_peak)).clamp(min=0.0)
            pois = torch.poisson(lam) / float(cfg.poisson_peak)
            p = (pois - clean)
            noise = noise + float(cfg.poisson_coef) * p

        noisy = clean + noise
        if cfg.clamp:
            noisy = noisy.clamp(0.0, 1.0)

        frames.append((noisy * 255.0).round().to(torch.uint8))

    frames_u8 = torch.stack(frames, dim=0).to(device)
    return frames_u8, exposures
