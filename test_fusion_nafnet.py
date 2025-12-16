from __future__ import annotations

import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

import augment
import fusion
import metrics
from dataset import list_sidd_pairs


def load_u8_chw(path: Path) -> torch.Tensor:
    im = Image.open(path).convert("RGB")
    arr = np.asarray(im)
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()  # (C,H,W) uint8


def save_u8_chw(path: Path, x_u8_chw: torch.Tensor) -> None:
    x = x_u8_chw.permute(1, 2, 0).contiguous().cpu().numpy()
    Image.fromarray(x).save(path)


def save_f32_01_chw_as_png(path: Path, x: torch.Tensor) -> None:
    x = x.detach().clamp(0.0, 1.0)
    x_u8 = (x * 255.0).round().to(torch.uint8)
    save_u8_chw(path, x_u8)


def psnr_torch(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-10) -> float:
    mse = (x - y).pow(2).mean().item()
    return 10.0 * math.log10(1.0 / (mse + eps))


def ssim_safe(x: torch.Tensor, y: torch.Tensor) -> float:
    try:
        return float(metrics.ssim(x.unsqueeze(0), y.unsqueeze(0)))
    except Exception:
        return float("nan")


def infer_tiled(net: nn.Module, x: torch.Tensor, tile: int = 512, overlap: int = 64) -> torch.Tensor:
    b, c, h, w = x.shape
    if h <= tile and w <= tile:
        return net(x)

    stride = tile - overlap
    if stride <= 0:
        raise ValueError("overlap must be < tile")

    out = torch.zeros_like(x)
    wgt = torch.zeros((1, 1, h, w), device=x.device, dtype=x.dtype)

    wy = torch.hann_window(tile, device=x.device, dtype=x.dtype).view(tile, 1)
    wx = torch.hann_window(tile, device=x.device, dtype=x.dtype).view(1, tile)
    win = (wy @ wx).view(1, 1, tile, tile).clamp_min(1e-6)

    for y0 in range(0, h, stride):
        for x0 in range(0, w, stride):
            y1 = min(y0 + tile, h)
            x1 = min(x0 + tile, w)
            y0_ = max(y1 - tile, 0)
            x0_ = max(x1 - tile, 0)

            patch = x[:, :, y0_:y1, x0_:x1]
            ph, pw = patch.shape[-2:]

            if ph != tile or pw != tile:
                patch = F.pad(patch, (0, tile - pw, 0, tile - ph), mode="reflect")

            pred = net(patch)[:, :, :ph, :pw]
            win_crop = win[:, :, :ph, :pw]

            out[:, :, y0_:y1, x0_:x1] += pred * win_crop
            wgt[:, :, y0_:y1, x0_:x1] += win_crop

    return out / wgt


def build_nafnet_from_baseline(cfg_model: dict) -> nn.Module:
    m = cfg_model.get("model", cfg_model)
    name = str(m.get("name", "nafnet")).lower()
    if name != "nafnet":
        raise ValueError(f"baseline.json must have model.name='nafnet', got {name!r}")

    from nafnet import NAFNet  # must exist in repo

    kwargs: Dict[str, Any] = dict(
        img_channel=int(m.get("img_channel", 3)),
        width=int(m.get("width", 32)),
        middle_blk_num=int(m.get("middle_blk_num", 1)),
        enc_blk_nums=[int(x) for x in m.get("enc_blk_nums", [1, 1, 1, 4])],
        dec_blk_nums=[int(x) for x in m.get("dec_blk_nums", [1, 1, 1, 1])],
    )
    try:
        return NAFNet(**kwargs)
    except TypeError:
        # if your local nafnet.py has a slightly different signature
        return NAFNet(
            img_channel=kwargs["img_channel"],
            width=kwargs["width"],
            middle_blk_num=kwargs["middle_blk_num"],
            enc_blk_nums=kwargs["enc_blk_nums"],
            dec_blk_nums=kwargs["dec_blk_nums"],
        )


def load_ckpt_weights(model: nn.Module, ckpt_path: Path) -> dict:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(sd, strict=True)
    return ckpt if isinstance(ckpt, dict) else {"model": "raw_state_dict"}


def pick_first_train_gt_path(train_json: dict) -> Path:
    data_root = Path(train_json["data_root"])
    all_pairs = list_sidd_pairs(data_root)

    seed = int(train_json.get("seed", 1337))
    rng = __import__("random").Random(seed)
    rng.shuffle(all_pairs)

    n_total = len(all_pairs)
    n_train = int(n_total * float(train_json.get("train_split", 0.95)))
    train_pairs = all_pairs[:n_train]

    if not train_pairs:
        raise RuntimeError("Empty train split")
    noisy_path, gt_path = train_pairs[0]
    return Path(gt_path)


def main() -> None:
    here = Path(__file__).resolve().parent

    train_json_path = here / "train.json"
    baseline_json_path = here / "baseline.json"

    if not train_json_path.exists():
        raise FileNotFoundError("train.json not found in project root")
    if not baseline_json_path.exists():
        raise FileNotFoundError("baseline.json not found in project root")

    cfg_train = json.loads(train_json_path.read_text(encoding="utf-8"))
    cfg_model = json.loads(baseline_json_path.read_text(encoding="utf-8"))

    gt_path = pick_first_train_gt_path(cfg_train)
    gt_u8 = load_u8_chw(gt_path)
    gt = gt_u8.float().div(255.0)

    augment_cfg = augment.AugmentCfg()
    fusion_cfg = fusion.FusionCfg(method="huber", n_best=4, huber_delta=0.03, irls_iters=2)

    ans_dir = here / "ans"
    ans_dir.mkdir(parents=True, exist_ok=True)

    # --- synth burst + fusion (Huber) ---
    t0 = time.perf_counter()
    frames_u8, exposures = augment.generate_burst_u8(gt_u8, augment_cfg)

    fused_u8, best_idx, scores, stats = fusion.fuse_n_best_robust(
        frames_u8=frames_u8,
        gt_u8=gt_u8,
        exposures=exposures,
        cfg=fusion_cfg,
    )
    t1 = time.perf_counter()

    # save burst images + normalized + fused
    save_u8_chw(ans_dir / "gt.png", gt_u8)
    for t in range(frames_u8.shape[0]):
        save_u8_chw(ans_dir / f"frame_{t:02d}_exp{exposures[t]:.2f}.png", frames_u8[t])

    frames = frames_u8.float().div(255.0)
    exp = torch.tensor(exposures, dtype=frames.dtype).view(-1, 1, 1, 1)
    frames_norm = (frames / exp.clamp(min=1e-6)).clamp(0.0, 1.0)
    for t in range(frames_norm.shape[0]):
        save_f32_01_chw_as_png(ans_dir / f"frame_{t:02d}_norm.png", frames_norm[t])

    save_u8_chw(ans_dir / "fused_huber.png", fused_u8)

    # also save comparison fusions on same selection (optional but useful)
    sel = frames_norm[best_idx]
    save_f32_01_chw_as_png(ans_dir / "fused_mean.png", fusion.fuse_mean(sel).clamp(0.0, 1.0))
    save_f32_01_chw_as_png(ans_dir / "fused_median.png", fusion.fuse_median(sel).clamp(0.0, 1.0))
    save_f32_01_chw_as_png(ans_dir / "fused_tukey.png", fusion.fuse_tukey_irls(sel, c=fusion_cfg.tukey_c, iters=fusion_cfg.irls_iters).clamp(0.0, 1.0))

    # --- load trained NAFNet ---
    run_dir = here / "runs" / "sidd_nafnet_median"
    ckpt_best = run_dir / "best.pt"
    ckpt_last = run_dir / "last.pt"
    if ckpt_best.exists():
        ckpt_path = ckpt_best
    elif ckpt_last.exists():
        ckpt_path = ckpt_last
    else:
        raise FileNotFoundError(f"No checkpoints found under {run_dir} (best.pt/last.pt)")

    if torch.cuda.is_available():
        device = torch.device(str(cfg_train.get("device", "cuda:0")))
        torch.backends.cudnn.benchmark = True
    else:
        device = torch.device("cpu")

    use_amp = bool(cfg_train.get("amp", True)) and (device.type == "cuda")

    net = build_nafnet_from_baseline(cfg_model).to(device).eval()
    ckpt = load_ckpt_weights(net, ckpt_path)

    # channels_last helps on cuda
    fused_in = fused_u8.float().div(255.0).unsqueeze(0)  # (1,3,H,W)
    if device.type == "cuda":
        net = net.to(memory_format=torch.channels_last)
        fused_in = fused_in.to(device).contiguous(memory_format=torch.channels_last)
    else:
        fused_in = fused_in.to(device)

    # --- inference ---
    t2 = time.perf_counter()
    with torch.inference_mode():
        if use_amp and device.type == "cuda":
            with torch.autocast("cuda", dtype=torch.float16):
                pred = infer_tiled(net, fused_in, tile=int(cfg_train.get("infer_tile", 512)), overlap=int(cfg_train.get("infer_overlap", 64)))
        else:
            pred = infer_tiled(net, fused_in, tile=int(cfg_train.get("infer_tile", 512)), overlap=int(cfg_train.get("infer_overlap", 64)))

    if device.type == "cuda":
        torch.cuda.synchronize()
    t3 = time.perf_counter()

    pred = pred.clamp(0.0, 1.0)[0].detach().cpu()  # (3,H,W)
    save_f32_01_chw_as_png(ans_dir / "nafnet_out.png", pred)

    # diff visualization
    diff = (pred - gt).abs().clamp(0.0, 1.0)
    save_f32_01_chw_as_png(ans_dir / "absdiff_nafnet_vs_gt.png", diff)

    # --- stats ---
    fused_f = fused_u8.float().div(255.0)
    psnr_fused = psnr_torch(fused_f, gt)
    ssim_fused = ssim_safe(fused_f, gt)
    psnr_pred = psnr_torch(pred, gt)
    ssim_pred = ssim_safe(pred, gt)

    psnr_best_frame = float(scores.max().item())
    gain_fusion_vs_best = psnr_fused - psnr_best_frame
    gain_model_vs_fused = psnr_pred - psnr_fused

    params = sum(p.numel() for p in net.parameters())

    out_stats: Dict[str, Any] = {
        "gt_path": str(gt_path),
        "exposures": exposures,
        "best_idx": best_idx,
        "psnr_scores_per_frame": [float(x) for x in scores.detach().cpu().tolist()],
        "augment_cfg": asdict(augment_cfg),
        "fusion_cfg": asdict(fusion_cfg),
        "fusion_stats_sel": stats,
        "psnr_fused_huber": psnr_fused,
        "ssim_fused_huber": ssim_fused,
        "psnr_nafnet_out": psnr_pred,
        "ssim_nafnet_out": ssim_pred,
        "gain_fusion_vs_best_frame": gain_fusion_vs_best,
        "gain_nafnet_vs_fused": gain_model_vs_fused,
        "timing_fusion_sec": (t1 - t0),
        "timing_infer_sec": (t3 - t2),
        "device": str(device),
        "use_amp": bool(use_amp),
        "ckpt_path": str(ckpt_path),
        "ckpt_epoch": int(ckpt.get("epoch", -1)) if isinstance(ckpt, dict) else -1,
        "model_params": int(params),
    }

    (ans_dir / "stats.json").write_text(json.dumps(out_stats, indent=2, ensure_ascii=False), encoding="utf-8")

    meta_lines = [
        "NAFNet + Huber fusion test on first TRAIN GT (synthetic burst).",
        f"gt_path={gt_path}",
        f"exposures={exposures}",
        f"best_idx={best_idx}",
        f"psnr_scores_per_frame={out_stats['psnr_scores_per_frame']}",
        f"psnr_best_frame={psnr_best_frame:.4f}",
        f"fusion_method={fusion_cfg.method}, n_best={fusion_cfg.n_best}, huber_delta={fusion_cfg.huber_delta}, iters={fusion_cfg.irls_iters}",
        f"psnr_fused_huber={psnr_fused:.4f}, ssim_fused_huber={ssim_fused:.6f}",
        f"gain_fusion_vs_best_frame={gain_fusion_vs_best:+.4f} dB",
        f"nafnet_ckpt={ckpt_path.name}, epoch={out_stats['ckpt_epoch']}, params={params} ({params/1e6:.2f}M)",
        f"psnr_nafnet_out={psnr_pred:.4f}, ssim_nafnet_out={ssim_pred:.6f}",
        f"gain_nafnet_vs_fused={gain_model_vs_fused:+.4f} dB",
        f"timing_fusion={(t1 - t0)*1000:.1f} ms",
        f"timing_infer={(t3 - t2)*1000:.1f} ms (tiled={int(cfg_train.get('infer_tile', 512))}, overlap={int(cfg_train.get('infer_overlap', 64))}, amp={use_amp})",
        "",
        "Saved files:",
        "  gt.png",
        "  frame_XX_exp*.png",
        "  frame_XX_norm.png",
        "  fused_huber.png / fused_mean.png / fused_median.png / fused_tukey.png",
        "  nafnet_out.png",
        "  absdiff_nafnet_vs_gt.png",
        "  stats.json",
    ]
    (ans_dir / "meta.txt").write_text("\n".join(meta_lines), encoding="utf-8")

    print(f"[OK] wrote results to {ans_dir}")


if __name__ == "__main__":
    main()
