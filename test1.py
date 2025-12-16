import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from nafnet import NAFNet


def load_image_rgb_01(path: Path) -> torch.Tensor:
    im = Image.open(path).convert("RGB")
    x = torch.from_numpy(np.array(im)).permute(2, 0, 1).contiguous()
    return x.float().div_(255.0).unsqueeze(0)  # (1,3,H,W) float32 [0,1]


def save_image_rgb_01(x: torch.Tensor, path: Path) -> None:
    x = x.detach().clamp(0.0, 1.0)[0]  # (3,H,W)
    x_u8 = (x.mul(255.0).round().byte().permute(1, 2, 0).contiguous().cpu().numpy())
    Image.fromarray(x_u8, mode="RGB").save(path)


def _safe_pad_reflect(patch: torch.Tensor, pad_w: int, pad_h: int) -> torch.Tensor:
    if pad_w <= 0 and pad_h <= 0:
        return patch
    ph, pw = patch.shape[-2:]
    mode = "reflect"
    if ph <= 1 or pw <= 1:
        mode = "constant"
    return F.pad(patch, (0, pad_w, 0, pad_h), mode=mode, value=0.0)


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
                patch = _safe_pad_reflect(patch, pad_w=tile - pw, pad_h=tile - ph)

            pred = net(patch)[:, :, :ph, :pw]
            win_crop = win[:, :, :ph, :pw]

            out[:, :, y0_:y1, x0_:x1] += pred * win_crop
            wgt[:, :, y0_:y1, x0_:x1] += win_crop

    return out / wgt


def build_nafnet_from_baseline(baseline_path: Path) -> nn.Module:
    cfg_model = json.loads(baseline_path.read_text(encoding="utf-8"))
    m = cfg_model["model"]
    name = str(m.get("name", "")).lower()
    if name != "nafnet":
        raise ValueError(f"baseline.json model.name must be 'nafnet', got {name!r}")

    return NAFNet(
        img_channel=int(m.get("img_channel", 3)),
        width=int(m.get("width", 32)),
        middle_blk_num=int(m.get("middle_blk_num", 1)),
        enc_blk_nums=[int(x) for x in m.get("enc_blk_nums", [1, 1, 1, 28])],
        dec_blk_nums=[int(x) for x in m.get("dec_blk_nums", [1, 1, 1, 1])],
        drop_out_rate=float(m.get("drop_out_rate", 0.0)),
        pad_mode=str(m.get("pad_mode", "reflect")),
    )


def main():
    img_path = Path("test.png")
    baseline_path = Path("baseline.json")

    ckpt_best = Path("runs/sidd_baseline/best.pt")
    ckpt_last = Path("runs/sidd_baseline/last.pt")
    out_path = Path("test_denoised.png")

    if not img_path.exists():
        raise FileNotFoundError("Не найден test.png в корне проекта")
    if not baseline_path.exists():
        raise FileNotFoundError("Не найден baseline.json в корне проекта")

    if ckpt_best.exists():
        ckpt_path = ckpt_best
    elif ckpt_last.exists():
        ckpt_path = ckpt_last
    else:
        raise FileNotFoundError("Не найдены веса: runs/sidd_baseline/best.pt или runs/sidd_baseline/last.pt")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    net = build_nafnet_from_baseline(baseline_path).to(device).eval()

    ckpt = torch.load(ckpt_path, map_location="cpu")
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    net.load_state_dict(sd, strict=True)

    x = load_image_rgb_01(img_path).to(device)

    if device.type == "cuda":
        net = net.to(memory_format=torch.channels_last)
        x = x.contiguous(memory_format=torch.channels_last)

    t0 = time.perf_counter()
    with torch.inference_mode():
        if device.type == "cuda":
            with torch.autocast("cuda", dtype=torch.float16):
                y = infer_tiled(net, x, tile=512, overlap=64)
        else:
            y = infer_tiled(net, x, tile=512, overlap=64)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()

    save_image_rgb_01(y.float(), out_path)

    params = sum(p.numel() for p in net.parameters())
    print(f"device: {device}")
    print(f"ckpt:   {ckpt_path}")
    print(f"params: {params:,} ({params/1e6:.2f}M)")
    print(f"in:     {tuple(x.shape)}")
    print(f"out:    {tuple(y.shape)}")
    print(f"time:   {(t1 - t0)*1000:.1f} ms")
    print(f"saved:  {out_path}")


if __name__ == "__main__":
    main()
