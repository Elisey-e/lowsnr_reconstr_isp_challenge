import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


# --------- модель (как в train.py) ---------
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


# --------- utils ---------
def load_image_rgb_01(path: Path) -> torch.Tensor:
    im = Image.open(path).convert("RGB")
    x = torch.from_numpy(__import__("numpy").array(im)).permute(2, 0, 1).contiguous()
    return x.float().div_(255.0).unsqueeze(0)  # (1,3,H,W) float32 [0,1]


def save_image_rgb_01(x: torch.Tensor, path: Path) -> None:
    x = x.detach().clamp(0.0, 1.0)[0]  # (3,H,W)
    x_u8 = (x.mul(255.0).round().byte().permute(1, 2, 0).contiguous().cpu().numpy())
    Image.fromarray(x_u8, mode="RGB").save(path)


def infer_tiled(net: nn.Module, x: torch.Tensor, tile: int = 512, overlap: int = 64) -> torch.Tensor:
    # x: (1,C,H,W)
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


def main():
    # --- пути (по умолчанию как у train.json save_dir) ---
    img_path = Path("test.png")
    ckpt_best = Path("runs/sidd_baseline/best.pt")
    ckpt_last = Path("runs/sidd_baseline/last.pt")
    out_path = Path("test_denoised.png")

    if not img_path.exists():
        raise FileNotFoundError("Не найден test.png в корне проекта")

    if ckpt_best.exists():
        ckpt_path = ckpt_best
    elif ckpt_last.exists():
        ckpt_path = ckpt_last
    else:
        raise FileNotFoundError("Не найдены веса: runs/sidd_baseline/best.pt или runs/sidd_baseline/last.pt")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    # --- модель должна совпадать с baseline.json, если ты его менял — поправь тут ---
    net = SimpleDenoiser(in_ch=3, width=64, depth=8).to(device).eval()

    ckpt = torch.load(ckpt_path, map_location="cpu")
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    net.load_state_dict(sd, strict=True)

    x = load_image_rgb_01(img_path).to(device)

    # ускорение/память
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
