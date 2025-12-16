from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset
from tqdm import tqdm


def _load_u8_chw(path: Path) -> torch.Tensor:
    im = Image.open(path).convert("RGB")
    arr = np.asarray(im)  # HWC uint8
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()  # CHW uint8


def _pad_reflect_u8(x: torch.Tensor, target: int) -> torch.Tensor:
    _, h, w = x.shape
    ph = max(0, target - h)
    pw = max(0, target - w)
    if ph == 0 and pw == 0:
        return x
    return F.pad(x, (0, pw, 0, ph), mode="reflect")


def _find_first(scene_dir: Path, patterns: List[str]) -> Optional[Path]:
    for pat in patterns:
        p = next(scene_dir.glob(pat), None)
        if p is not None:
            return p
    return None


def list_sidd_pairs(data_root: str | Path) -> List[Tuple[Path, Path]]:
    root = Path(data_root)
    scene_dirs = [p for p in sorted(root.iterdir()) if p.is_dir()]
    pairs: List[Tuple[Path, Path]] = []

    for sd in scene_dirs:
        gt = _find_first(sd, [
            "GT_SRGB_010.PNG",
            "*_GT_SRGB_010.PNG",
            "GT_SRGB_*.PNG",
            "*_GT_SRGB_*.PNG",
        ])
        noisy = _find_first(sd, [
            "NOISY_SRGB_010.PNG",
            "*_NOISY_SRGB_010.PNG",
            "NOISY_SRGB_*.PNG",
            "*_NOISY_SRGB_*.PNG",
        ])
        if gt is None or noisy is None:
            continue
        pairs.append((noisy, gt))

    if not pairs:
        raise RuntimeError(f"No (NOISY, GT) pairs found under {root}")

    return pairs


class NoiseDataset(Dataset):
    def __init__(
        self,
        pairs: List[Tuple[Path, Path]],
        split: str,
        patch_size: int = 256,
        samples_per_image: int = 50,
        val_patches_per_image: int = 4,
        preload: bool = True,
        share_memory: bool = False,
        show_preload_pbar: bool = True,
    ):
        self.split = split
        self.patch_size = int(patch_size)
        self.samples_per_image = int(samples_per_image)
        self.val_patches_per_image = int(val_patches_per_image)

        self.noisy_paths = [p[0] for p in pairs]
        self.gt_paths = [p[1] for p in pairs]
        self.names = [p.parent.name for p in self.gt_paths]

        self.preload = bool(preload)
        self.share_memory = bool(share_memory)

        self.noisy_u8: Optional[List[torch.Tensor]] = None
        self.gt_u8: Optional[List[torch.Tensor]] = None

        if self.preload:
            nimgs: List[torch.Tensor] = []
            gimgs: List[torch.Tensor] = []
            it = zip(self.noisy_paths, self.gt_paths)
            if show_preload_pbar:
                it = tqdm(list(it), desc=f"preload[{split}]", unit="img", ncols=100)
            for npth, gpth in it:
                n = _load_u8_chw(npth)
                g = _load_u8_chw(gpth)
                if self.share_memory:
                    n = n.share_memory_()
                    g = g.share_memory_()
                nimgs.append(n)
                gimgs.append(g)
            self.noisy_u8 = nimgs
            self.gt_u8 = gimgs

    def __len__(self) -> int:
        if self.split == "train":
            return len(self.gt_paths) * self.samples_per_image
        return len(self.gt_paths) * self.val_patches_per_image

    def _get_pair_u8(self, img_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.noisy_u8 is not None and self.gt_u8 is not None:
            return self.noisy_u8[img_idx], self.gt_u8[img_idx]
        return _load_u8_chw(self.noisy_paths[img_idx]), _load_u8_chw(self.gt_paths[img_idx])

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor | str]:
        if self.split == "train":
            img_idx = idx // self.samples_per_image
            noisy_u8, gt_u8 = self._get_pair_u8(img_idx)
            noisy_u8 = _pad_reflect_u8(noisy_u8, self.patch_size)
            gt_u8 = _pad_reflect_u8(gt_u8, self.patch_size)

            _, h, w = gt_u8.shape
            top = int(torch.randint(0, h - self.patch_size + 1, (1,)).item())
            left = int(torch.randint(0, w - self.patch_size + 1, (1,)).item())

            noisy = noisy_u8[:, top:top + self.patch_size, left:left + self.patch_size]
            gt = gt_u8[:, top:top + self.patch_size, left:left + self.patch_size]

            if torch.rand(()) < 0.5:
                noisy = torch.flip(noisy, dims=[2]); gt = torch.flip(gt, dims=[2])
            if torch.rand(()) < 0.5:
                noisy = torch.flip(noisy, dims=[1]); gt = torch.flip(gt, dims=[1])

            noisy = noisy.float().div_(255.0)
            gt = gt.float().div_(255.0)
        else:
            img_idx = idx // self.val_patches_per_image
            noisy_u8, gt_u8 = self._get_pair_u8(img_idx)
            noisy_u8 = _pad_reflect_u8(noisy_u8, self.patch_size)
            gt_u8 = _pad_reflect_u8(gt_u8, self.patch_size)

            _, h, w = gt_u8.shape
            top = (h - self.patch_size) // 2
            left = (w - self.patch_size) // 2

            noisy = noisy_u8[:, top:top + self.patch_size, left:left + self.patch_size].float().div_(255.0)
            gt = gt_u8[:, top:top + self.patch_size, left:left + self.patch_size].float().div_(255.0)

        return {"noisy": noisy, "gt": gt, "name": self.names[img_idx]}
