from __future__ import annotations

import json
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

import metrics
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


def build_model(cfg_model: dict) -> nn.Module:
    m = cfg_model["model"]
    name = str(m.get("name", "simple")).lower()

    if name == "nafnet":
        from nafnet import NAFNet
        return NAFNet(
            img_channel=int(m.get("img_channel", 3)),
            width=int(m.get("width", 32)),
            middle_blk_num=int(m.get("middle_blk_num", 1)),
            enc_blk_nums=[int(x) for x in m.get("enc_blk_nums", [1, 1, 1, 28])],
            dec_blk_nums=[int(x) for x in m.get("dec_blk_nums", [1, 1, 1, 1])],
            drop_out_rate=float(m.get("drop_out_rate", 0.0)),
            pad_mode=str(m.get("pad_mode", "reflect")),
        )

    if name == "simple":
        return SimpleDenoiser(
            in_ch=int(m.get("img_channel", 3)),
            width=int(m.get("width", 64)),
            depth=int(m.get("depth", 8)),
        )

    raise ValueError(f"Unknown model.name={name!r}")


def train_epoch(model, loader, optim, device, scaler, use_amp: bool, writer: SummaryWriter | None, log_every: int, step0: int, pbar_desc: str):
    model.train()
    loss_sum = 0.0
    n = 0
    step = step0

    pbar = tqdm(loader, desc=pbar_desc, ncols=100, leave=False)
    for batch in pbar:
        noisy = batch["noisy"].to(device, non_blocking=True)
        gt = batch["gt"].to(device, non_blocking=True)

        optim.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            pred = model(noisy)
            loss = F.l1_loss(pred, gt)

        if scaler is None:
            loss.backward()
            optim.step()
        else:
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()

        bsz = noisy.size(0)
        loss_sum += loss.item() * bsz
        n += bsz
        pbar.set_postfix(l1=f"{loss.item():.4f}")

        if writer is not None and log_every > 0 and (step % log_every == 0):
            writer.add_scalar("train/l1", float(loss.item()), step)
            writer.add_scalar("train/lr", float(optim.param_groups[0]["lr"]), step)

        step += 1

    return {"l1": loss_sum / max(1, n), "step": step}


@torch.inference_mode()
def validate_epoch(model, loader, device, pbar_desc: str):
    model.eval()
    loss_sum = 0.0
    psnr_sum = 0.0
    ssim_sum = 0.0
    n = 0

    pbar = tqdm(loader, desc=pbar_desc, ncols=100, leave=False)
    for batch in pbar:
        noisy = batch["noisy"].to(device, non_blocking=True)
        gt = batch["gt"].to(device, non_blocking=True)

        pred = model(noisy).clamp(0.0, 1.0)
        loss = F.l1_loss(pred, gt)

        bsz = noisy.size(0)
        loss_sum += loss.item() * bsz

        psnr_sum += metrics.psnr(pred, gt) * bsz
        ssim_sum += metrics.ssim(pred, gt) * bsz

        n += bsz
        pbar.set_postfix(l1=f"{loss.item():.4f}")

    n = max(1, n)
    return {"l1": loss_sum / n, "psnr": psnr_sum / n, "ssim": ssim_sum / n}


def main():
    cfg_train = json.loads(Path("train.json").read_text(encoding="utf-8"))
    cfg_model = json.loads(Path("baseline.json").read_text(encoding="utf-8"))

    seed = int(cfg_train["seed"])
    _set_seed(seed)

    if torch.cuda.is_available():
        device = torch.device(str(cfg_train.get("device", "cuda:0")))
        torch.backends.cudnn.benchmark = True
    else:
        device = torch.device("cpu")

    use_amp = bool(cfg_train.get("amp", True)) and (device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp) if use_amp else None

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

    model = build_model(cfg_model).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=float(cfg_train["lr"]))

    save_dir = Path(cfg_train["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)

    tb_enable = bool(cfg_train.get("tensorboard", True))
    tb_dir = Path(str(cfg_train.get("tb_dir", save_dir / "tb")))
    writer = SummaryWriter(log_dir=str(tb_dir)) if tb_enable else None

    log_every = int(cfg_train.get("tb_log_every", 50))

    best_psnr = -1.0
    epochs = int(cfg_train["epochs"])
    global_step = 0

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        tr = train_epoch(
            model, dl_train, optim, device, scaler, use_amp,
            writer=writer, log_every=log_every, step0=global_step,
            pbar_desc=f"train e{epoch:03d}",
        )
        global_step = int(tr["step"])

        va = validate_epoch(model, dl_val, device, pbar_desc=f"val   e{epoch:03d}")

        print(
            f"epoch {epoch:03d} | train_l1={tr['l1']:.6f} | "
            f"val_l1={va['l1']:.6f} | val_psnr={va['psnr']:.3f} | val_ssim={va['ssim']:.4f}"
        )

        if writer is not None:
            writer.add_scalar("epoch/train_l1", float(tr["l1"]), epoch)
            writer.add_scalar("epoch/val_l1", float(va["l1"]), epoch)
            writer.add_scalar("epoch/val_psnr", float(va["psnr"]), epoch)
            writer.add_scalar("epoch/val_ssim", float(va["ssim"]), epoch)
            writer.add_scalar("epoch/seconds_total", float(time.time() - t0), epoch)

        ckpt = {"epoch": epoch, "model": model.state_dict(), "optim": optim.state_dict(), "val": va, "global_step": global_step}
        torch.save(ckpt, save_dir / "last.pt")
        if va["psnr"] > best_psnr:
            best_psnr = va["psnr"]
            torch.save(ckpt, save_dir / "best.pt")

    if writer is not None:
        writer.flush()
        writer.close()


if __name__ == "__main__":
    main()
