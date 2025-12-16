from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch


def _psnr_per_frame(frames: torch.Tensor, gt: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    t = frames.shape[0]
    gt_b = gt.unsqueeze(0).expand(t, -1, -1, -1)
    mse = (frames - gt_b).pow(2).mean(dim=(1, 2, 3))
    one = frames.new_tensor(1.0)
    return 10.0 * torch.log10(one / (mse + eps))


def _psnr_single(x: torch.Tensor, gt: torch.Tensor, eps: float = 1e-10) -> float:
    mse = (x - gt).pow(2).mean()
    one = x.new_tensor(1.0)
    return float((10.0 * torch.log10(one / (mse + eps))).item())


def n_best_indices_by_psnr(frames: torch.Tensor, gt: torch.Tensor, n_best: int) -> Tuple[List[int], torch.Tensor]:
    scores = _psnr_per_frame(frames, gt)  # (T,)
    k = min(int(n_best), int(frames.shape[0]))
    top = torch.topk(scores, k=k, largest=True, sorted=True)
    return top.indices.tolist(), scores


def fuse_mean(frames: torch.Tensor) -> torch.Tensor:
    return frames.mean(dim=0)


def fuse_median(frames: torch.Tensor) -> torch.Tensor:
    return frames.median(dim=0).values


def fuse_trimmed_mean(frames: torch.Tensor, trim_k: int = 1) -> torch.Tensor:
    k = int(trim_k)
    t = int(frames.shape[0])
    if t <= 2 * k:
        return fuse_mean(frames)
    s, _ = frames.sort(dim=0)
    return s[k:t - k].mean(dim=0)


def fuse_huber_irls(frames: torch.Tensor, delta: float = 0.03, iters: int = 2, eps: float = 1e-8) -> torch.Tensor:
    y = frames.mean(dim=0)
    d = float(delta)
    for _ in range(int(iters)):
        num = torch.zeros_like(y)
        den = torch.zeros_like(y)
        for t in range(frames.shape[0]):
            r = frames[t] - y
            a = r.abs()
            w = torch.where(a <= d, torch.ones_like(a), d / (a + eps))
            num += w * frames[t]
            den += w
        y = num / (den + eps)
    return y


def fuse_tukey_irls(frames: torch.Tensor, c: float = 0.05, iters: int = 2, eps: float = 1e-8) -> torch.Tensor:
    y = frames.mean(dim=0)
    cc = float(c)
    for _ in range(int(iters)):
        num = torch.zeros_like(y)
        den = torch.zeros_like(y)
        for t in range(frames.shape[0]):
            r = frames[t] - y
            a = r.abs()
            u2 = (r / (cc + eps)).pow(2)
            w = torch.zeros_like(r)
            m = a <= cc
            w[m] = (1.0 - u2[m]).pow(2)
            num += w * frames[t]
            den += w
        y = num / (den + eps)
    return y


@dataclass(frozen=True)
class FusionCfg:
    n_best: int = 4
    method: str = "trimmed_mean"   # "mean" | "median" | "trimmed_mean" | "huber" | "tukey"
    trim_k: int = 1
    irls_iters: int = 2
    huber_delta: float = 0.03
    tukey_c: float = 0.05


def _fuse_selected(sel: torch.Tensor, cfg: FusionCfg) -> torch.Tensor:
    m = str(cfg.method).lower()
    if m == "mean":
        return fuse_mean(sel)
    if m == "median":
        return fuse_median(sel)
    if m == "trimmed_mean":
        return fuse_trimmed_mean(sel, trim_k=cfg.trim_k)
    if m == "huber":
        return fuse_huber_irls(sel, delta=cfg.huber_delta, iters=cfg.irls_iters)
    if m == "tukey":
        return fuse_tukey_irls(sel, c=cfg.tukey_c, iters=cfg.irls_iters)
    raise ValueError(f"Unknown fusion method: {cfg.method!r}")


def fuse_n_best_robust(
    frames_u8: torch.Tensor,
    gt_u8: torch.Tensor,
    exposures: List[float],
    cfg: FusionCfg = FusionCfg(),
) -> tuple[torch.Tensor, List[int], torch.Tensor, Dict[str, float]]:
    frames = frames_u8.float().div(255.0)
    gt = gt_u8.float().div(255.0)

    exp = torch.tensor(exposures, device=frames.device, dtype=frames.dtype).view(-1, 1, 1, 1)
    frames_norm = (frames / exp.clamp(min=1e-6)).clamp(0.0, 1.0)

    best_idx, scores = n_best_indices_by_psnr(frames_norm, gt, cfg.n_best)
    sel = frames_norm[best_idx]  # (K,C,H,W)

    fused = _fuse_selected(sel, cfg).clamp(0.0, 1.0)

    # базовые сравнения на тех же sel
    mean_img = fuse_mean(sel).clamp(0.0, 1.0)
    median_img = fuse_median(sel).clamp(0.0, 1.0)
    huber_img = fuse_huber_irls(sel, delta=cfg.huber_delta, iters=cfg.irls_iters).clamp(0.0, 1.0)
    tukey_img = fuse_tukey_irls(sel, c=cfg.tukey_c, iters=cfg.irls_iters).clamp(0.0, 1.0)

    psnr_best_frame = float(scores.max().item())
    stats = {
        "psnr_best_frame": psnr_best_frame,
        "psnr_mean_sel": _psnr_single(mean_img, gt),
        "psnr_median_sel": _psnr_single(median_img, gt),
        "psnr_huber_sel": _psnr_single(huber_img, gt),
        "psnr_tukey_sel": _psnr_single(tukey_img, gt),
        "psnr_fused_method": _psnr_single(fused, gt),
    }
    stats["gain_method_vs_best"] = stats["psnr_fused_method"] - stats["psnr_best_frame"]
    stats["gain_method_vs_mean"] = stats["psnr_fused_method"] - stats["psnr_mean_sel"]

    fused_u8 = (fused * 255.0).round().to(torch.uint8)
    return fused_u8, best_idx, scores, stats
