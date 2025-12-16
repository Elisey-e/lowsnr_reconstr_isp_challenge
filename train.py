from __future__ import annotations

import json
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import NoiseDataset, list_sidd_pairs


class SimpleDenoiser(nn.Module):
    def __init__(self, in_ch=3, width=64, depth=8):
        super().__init__()
        layers = [nn.Conv2d(in_ch, width, 3, 1, 1), nn.ReLU(inplace=True)]
        for _ in range(depth - 2):
            layers += [nn.Conv2d(width, width, 3, 1, 1), nn.ReLU(inplace=True)]
        layers += [nn.Conv2d(width, in_ch, 3, 1, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return x - self.net(x)


def _set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def psnr(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-10) -> float:
    mse = F.mse_loss(x, y).item()
    return 10.0 * __import__("math").log10(1.0 / (mse + eps))


def train_epoch(model, loader, optim, device, pbar_desc: str):
    model.train()
    loss_sum = 0.0
    n = 0

    pbar = tqdm(loader, desc=pbar_desc, ncols=100, leave=False)
    for batch in pbar:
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
        pbar.set_postfix(l1=f"{loss.item():.4f}")

    return {"l1": loss_sum / max(1, n)}


@torch.inference_mode()
def validate_epoch(model, loader, device, pbar_desc: str):
    model.eval()
    loss_sum = 0.0
    psnr_sum = 0.0
    n = 0

    pbar = tqdm(loader, desc=pbar_desc, ncols=100, leave=False)
    for batch in pbar:
        noisy = batch["noisy"].to(device, non_blocking=True)
        gt = batch["gt"].to(device, non_blocking=True)

        pred = model(noisy).clamp(0.0, 1.0)
        loss = F.l1_loss(pred, gt)

        bsz = noisy.size(0)
        loss_sum += loss.item() * bsz
        psnr_sum += psnr(pred, gt) * bsz
        n += bsz

        pbar.set_postfix(l1=f"{loss.item():.4f}")

    n = max(1, n)
    return {"l1": loss_sum / n, "psnr": psnr_sum / n}


def main():
    cfg_train = json.loads(Path("train.json").read_text(encoding="utf-8"))
    cfg_model = json.loads(Path("baseline.json").read_text(encoding="utf-8"))

    seed = int(cfg_train["seed"])
    _set_seed(seed)

    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    data_root = Path(cfg_train["data_root"])
    all_pairs = list_sidd_pairs(data_root)

    rng = random.Random(seed)
    rng.shuffle(all_pairs)

    n_total = len(all_pairs)
    n_train = int(n_total * float(cfg_train["train_split"]))
    train_pairs = all_pairs[:n_train]
    val_pairs = all_pairs[n_train:]

    patch = int(cfg_train["patch_size"])
    preload = bool(cfg_train.get("preload", True))
    share_memory = bool(cfg_train.get("share_memory", False))
    show_preload_pbar = bool(cfg_train.get("show_preload_pbar", True))

    ds_train = NoiseDataset(
        pairs=train_pairs,
        split="train",
        patch_size=patch,
        samples_per_image=int(cfg_train["samples_per_image"]),
        val_patches_per_image=int(cfg_train["val_patches_per_image"]),
        preload=preload,
        share_memory=share_memory,
        show_preload_pbar=show_preload_pbar,
    )
    ds_val = NoiseDataset(
        pairs=val_pairs,
        split="val",
        patch_size=patch,
        samples_per_image=int(cfg_train["samples_per_image"]),
        val_patches_per_image=int(cfg_train["val_patches_per_image"]),
        preload=preload,
        share_memory=share_memory,
        show_preload_pbar=show_preload_pbar,
    )

    num_workers = int(cfg_train["num_workers"])
    dl_train = DataLoader(
        ds_train,
        batch_size=int(cfg_train["batch_size"]),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(num_workers > 0),
        prefetch_factor=4 if num_workers > 0 else None,
    )
    dl_val = DataLoader(
        ds_val,
        batch_size=int(cfg_train["batch_size"]),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        persistent_workers=(num_workers > 0),
        prefetch_factor=4 if num_workers > 0 else None,
    )

    mcfg = cfg_model["model"]
    model = SimpleDenoiser(in_ch=3, width=int(mcfg["width"]), depth=int(mcfg["depth"])).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=float(cfg_train["lr"]))

    save_dir = Path(cfg_train["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)

    best_psnr = -1.0
    epochs = int(cfg_train["epochs"])

    for epoch in range(1, epochs + 1):
        tr = train_epoch(model, dl_train, optim, device, pbar_desc=f"train e{epoch:03d}")
        va = validate_epoch(model, dl_val, device, pbar_desc=f"val   e{epoch:03d}")

        print(f"epoch {epoch:03d} | train_l1={tr['l1']:.6f} | val_l1={va['l1']:.6f} | val_psnr={va['psnr']:.3f}")

        ckpt = {"epoch": epoch, "model": model.state_dict(), "optim": optim.state_dict(), "val": va}
        torch.save(ckpt, save_dir / "last.pt")
        if va["psnr"] > best_psnr:
            best_psnr = va["psnr"]
            torch.save(ckpt, save_dir / "best.pt")


if __name__ == "__main__":
    main()
