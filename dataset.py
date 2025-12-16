from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset
from tqdm import tqdm

import augment
import fusion


def _load_u8_chw(path: Path) -> torch.Tensor:
    im = Image.open(path).convert("RGB")
    arr = np.asarray(im)
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def _save_u8_chw(path: Path, x_u8_chw: torch.Tensor) -> None:
    x = x_u8_chw.permute(1, 2, 0).contiguous().cpu().numpy()
    Image.fromarray(x).save(path)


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
    _saved_train_fusion_example = False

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
        augment_cfg: augment.AugmentCfg = augment.AugmentCfg(),
        fusion_cfg: fusion.FusionCfg = fusion.FusionCfg(method="tukey", tukey_c=0.05, irls_iters=2),
        save_fusion_example: bool = True,
        fusion_res_dir: str | Path = "fusion_res",
        fusion_seed: int = 1337,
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

        self.augment_cfg = augment_cfg
        self.fusion_cfg = fusion_cfg
        self.save_fusion_example = bool(save_fusion_example)
        self.fusion_res_dir = Path(fusion_res_dir)
        self.fusion_seed = int(fusion_seed)

        self.gt_u8: Optional[List[torch.Tensor]] = None
        self.fused_u8: Optional[List[torch.Tensor]] = None

        if self.preload:
            gimgs: List[torch.Tensor] = []
            it = self.gt_paths
            if show_preload_pbar:
                it = tqdm(list(it), desc=f"preload[{split}]", unit="img", ncols=100)
            for gpth in it:
                g = _load_u8_chw(gpth)
                if self.share_memory:
                    g = g.share_memory_()
                gimgs.append(g)

            self.gt_u8 = gimgs
            self._build_fusions_after_preload(show_pbar=show_preload_pbar)

    def _build_fusions_after_preload(self, show_pbar: bool = True) -> None:
        if self.gt_u8 is None:
            return

        cpu_state = torch.random.get_rng_state()
        cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        torch.manual_seed(self.fusion_seed)

        fused_list: List[torch.Tensor] = []
        it = range(len(self.gt_u8))
        if show_pbar:
            it = tqdm(list(it), desc=f"burst+fusion[{self.split}]", unit="img", ncols=100)

        for i in it:
            gt_u8 = self.gt_u8[i]
            frames_u8, exposures = augment.generate_burst_u8(gt_u8, self.augment_cfg)

            fused_u8, best_idx, scores, stats = fusion.fuse_n_best_robust(
                frames_u8=frames_u8,
                gt_u8=gt_u8,
                exposures=exposures,
                cfg=self.fusion_cfg,
            )

            if self.share_memory:
                fused_u8 = fused_u8.share_memory_()
            fused_list.append(fused_u8)

            if (
                self.split == "train"
                and self.save_fusion_example
                and (not NoiseDataset._saved_train_fusion_example)
                and i == 0
            ):
                self.fusion_res_dir.mkdir(parents=True, exist_ok=True)
                _save_u8_chw(self.fusion_res_dir / "gt.png", gt_u8)
                _save_u8_chw(self.fusion_res_dir / "fused.png", fused_u8)
                for t in range(frames_u8.shape[0]):
                    exp = exposures[t]
                    _save_u8_chw(self.fusion_res_dir / f"frame_{t:02d}_exp{exp:.2f}.png", frames_u8[t])

                (self.fusion_res_dir / "meta.txt").write_text(
                    "Saved first TRAIN sample burst/fusion.\n"
                    f"exposures={exposures}\n"
                    f"n_best={self.fusion_cfg.n_best}\n"
                    f"method={self.fusion_cfg.method}\n"
                    f"best_idx={best_idx}\n"
                    f"psnr_scores_per_frame={scores.detach().cpu().tolist()}\n"
                    f"psnr_best_frame={stats['psnr_best_frame']:.4f}\n"
                    f"psnr_mean_sel={stats['psnr_mean_sel']:.4f}\n"
                    f"psnr_median_sel={stats['psnr_median_sel']:.4f}\n"
                    f"psnr_huber_sel={stats['psnr_huber_sel']:.4f}\n"
                    f"psnr_tukey_sel={stats['psnr_tukey_sel']:.4f}\n"
                    f"psnr_fused_method={stats['psnr_fused_method']:.4f}\n"
                    f"gain_method_vs_best={stats['gain_method_vs_best']:+.4f}\n"
                    f"gain_method_vs_mean={stats['gain_method_vs_mean']:+.4f}\n",
                    encoding="utf-8",
                )
                NoiseDataset._saved_train_fusion_example = True

        self.fused_u8 = fused_list

        torch.random.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)

    def _get_pair_u8(self, img_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.fused_u8 is not None and self.gt_u8 is not None:
            return self.fused_u8[img_idx], self.gt_u8[img_idx]

        gt_u8 = _load_u8_chw(self.gt_paths[img_idx])
        frames_u8, exposures = augment.generate_burst_u8(gt_u8, self.augment_cfg)
        fused_u8, _, _, _ = fusion.fuse_n_best_robust(frames_u8, gt_u8, exposures, self.fusion_cfg)
        return fused_u8, gt_u8


    def __len__(self) -> int:
        if self.split == "train":
            return len(self.gt_paths) * self.samples_per_image
        return len(self.gt_paths) * self.val_patches_per_image

    def _get_pair_u8(self, img_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.fused_u8 is not None and self.gt_u8 is not None:
            return self.fused_u8[img_idx], self.gt_u8[img_idx]

        gt_u8 = _load_u8_chw(self.gt_paths[img_idx])
        frames_u8, exposures = augment.generate_burst_u8(gt_u8, self.augment_cfg)
        fused_u8, _, _ = fusion.fuse_n_best_robust(frames_u8, gt_u8, exposures, self.fusion_cfg)
        return fused_u8, gt_u8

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
