from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn.functional as F

from tqdm import tqdm


def psnr(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-10) -> float:
    mse = F.mse_loss(x, y).item()
    return 10.0 * math.log10(1.0 / (mse + eps))


def train_one_epoch(model, loader, optim, device) -> Dict[str, float]:
    model.train()
    loss_sum = 0.0
    n = 0

    for batch in tqdm(loader):
        noisy = batch["noisy"].to(device, non_blocking=True)
        gt = batch["gt"].to(device, non_blocking=True)

        pred = model(noisy)
        loss = F.l1_loss(pred, gt)

        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()

        bsz = noisy.size(0)
        loss_sum += loss.item() * bsz
        n += bsz

    return {"l1": loss_sum / max(1, n)}


@torch.inference_mode()
def validate(model, loader, device) -> Dict[str, float]:
    model.eval()
    loss_sum = 0.0
    psnr_sum = 0.0
    n = 0

    for batch in loader:
        noisy = batch["noisy"].to(device, non_blocking=True)
        gt = batch["gt"].to(device, non_blocking=True)

        pred = model(noisy).clamp(0.0, 1.0)
        loss = F.l1_loss(pred, gt)

        bsz = noisy.size(0)
        loss_sum += loss.item() * bsz
        psnr_sum += psnr(pred, gt) * bsz
        n += bsz

    n = max(1, n)
    return {"l1": loss_sum / n, "psnr": psnr_sum / n}
