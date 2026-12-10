"""Lightweight 3-level U-Net for binary foreground OE logo segmentation."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


_CACHED_DEVICE: torch.device | None = None


def get_device() -> torch.device:
    global _CACHED_DEVICE
    import os
    import subprocess
    import sys

    forced = os.environ.get("OE_DEVICE", "").strip().lower()
    if forced in ("cpu", "cuda", "mps"):
        return torch.device(forced)
    if _CACHED_DEVICE is not None:
        return _CACHED_DEVICE
    if torch.cuda.is_available():
        _CACHED_DEVICE = torch.device("cuda")
        return _CACHED_DEVICE
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        # Probe MPS conv+backward in a subprocess because macOS/PyTorch MPS SDK
        # mismatches raise an Objective-C NSException (SIGABRT) uncatchable in-process.
        probe = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import torch, torch.nn.functional as F; "
                    "x=torch.randn(1,2,4,4,device='mps',requires_grad=True); "
                    "F.conv2d(x,torch.randn(2,2,3,3,device='mps')).sum().backward(); "
                    "torch.mps.synchronize()"
                ),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if probe.returncode == 0:
            _CACHED_DEVICE = torch.device("mps")
            return _CACHED_DEVICE
    _CACHED_DEVICE = torch.device("cpu")
    return _CACHED_DEVICE


class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, num_groups: int = 8):
        super().__init__()
        g = min(num_groups, out_ch)
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(g, out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(g, out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SmallUNet(nn.Module):
    """3-level encoder/decoder U-Net (16, 32, 64 channels) with single-channel logit output."""

    def __init__(self, in_channels: int = 3, base_channels: int = 16):
        super().__init__()
        c1, c2, c3 = base_channels, base_channels * 2, base_channels * 4

        self.enc1 = DoubleConv(in_channels, c1)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = DoubleConv(c1, c2)
        self.pool2 = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(c2, c3)

        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(c3, c2, kernel_size=1),
        )
        self.dec2 = DoubleConv(c2 * 2, c2)
        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(c2, c1, kernel_size=1),
        )
        self.dec1 = DoubleConv(c1 * 2, c1)
        self.head = nn.Conv2d(c1, 1, kernel_size=1)
        # Initialize output bias to foreground prior (~6.3% OE logo coverage -> logit ~ -2.7)
        # to prevent random-init all-foreground collapse under class imbalance.
        nn.init.constant_(self.head.bias, -2.7)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        b = self.bottleneck(self.pool2(e2))

        d2 = self.up2(b)
        if d2.shape[-2:] != e2.shape[-2:]:
            d2 = F.interpolate(d2, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(d2)
        if d1.shape[-2:] != e1.shape[-2:]:
            d1 = F.interpolate(d1, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        return self.head(d1)


class BCEDiceLoss(nn.Module):
    """Combined Binary Cross-Entropy with Logits + Soft Dice Loss."""

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        inter = (probs * targets).sum(dim=(1, 2, 3))
        denom = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
        dice_loss = 1.0 - ((2.0 * inter + self.eps) / (denom + self.eps)).mean()
        return bce_loss + dice_loss


class OESegmentationDataset(Dataset):
    """Paired RGB image + binary foreground mask dataset resized to (width, height)."""

    def __init__(
        self,
        image_paths: list[str | Path],
        mask_paths: list[str | Path],
        size: tuple[int, int] = (512, 288),
        augment: bool = False,
    ):
        if len(image_paths) != len(mask_paths) or not image_paths:
            raise ValueError(f"Invalid image/mask pair counts: {len(image_paths)} vs {len(mask_paths)}")
        self.image_paths = [Path(p) for p in image_paths]
        self.mask_paths = [Path(p) for p in mask_paths]
        self.size = size  # (width, height)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        with Image.open(self.image_paths[idx]) as img:
            rgb = img.convert("RGB").resize(self.size, Image.Resampling.BILINEAR)
        with Image.open(self.mask_paths[idx]) as m:
            mask = m.convert("L").resize(self.size, Image.Resampling.NEAREST)

        if self.augment:
            if random.random() > 0.5:
                rgb = rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if random.random() > 0.5:
                rgb = rgb.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                mask = mask.transpose(Image.Transpose.FLIP_TOP_BOTTOM)

        img_arr = np.asarray(rgb, dtype=np.float32) / 255.0
        img_t = torch.from_numpy(img_arr).permute(2, 0, 1)

        mask_arr = (np.asarray(mask, dtype=np.float32) > 127.0).astype(np.float32)
        mask_t = torch.from_numpy(mask_arr).unsqueeze(0)
        return img_t, mask_t


def compute_binary_seg_metrics(pred_bin: np.ndarray, target_bin: np.ndarray, eps: float = 1e-6) -> dict[str, float]:
    """Compute Dice, IoU, precision, and recall for a single binary (H, W) prediction/target pair."""
    p = pred_bin.astype(bool)
    t = target_bin.astype(bool)
    tp = float(np.sum(p & t))
    fp = float(np.sum(p & ~t))
    fn = float(np.sum(~p & t))

    dice = (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps)
    iou = (tp + eps) / (tp + fp + fn + eps)
    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)
    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
    }


def evaluate_unet(
    model: nn.Module,
    val_images: list[str | Path],
    val_masks: list[str | Path],
    size: tuple[int, int] = (512, 288),
    device: torch.device | None = None,
    save_predictions_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate a trained U-Net on held-out real validation images and return per-image + mean metrics."""
    dev = device or get_device()
    model.eval()
    ds = OESegmentationDataset(val_images, val_masks, size=size, augment=False)

    if save_predictions_dir is not None:
        Path(save_predictions_dir).mkdir(parents=True, exist_ok=True)

    per_image = []
    with torch.no_grad():
        for idx in range(len(ds)):
            img_t, mask_t = ds[idx]
            logits = model(img_t.unsqueeze(0).to(dev))
            probs = torch.sigmoid(logits).squeeze(0).squeeze(0).cpu().numpy()
            pred_bin = probs >= 0.5
            target_bin = mask_t.squeeze(0).numpy() >= 0.5

            m = compute_binary_seg_metrics(pred_bin, target_bin)
            m["image"] = Path(val_images[idx]).name
            per_image.append(m)

            if save_predictions_dir is not None:
                pred_img = Image.fromarray((pred_bin.astype(np.uint8) * 255), mode="L")
                pred_img.save(Path(save_predictions_dir) / f"{Path(val_images[idx]).stem}_pred.png")

    summary = {
        metric: float(np.mean([r[metric] for r in per_image]))
        for metric in ("dice", "iou", "precision", "recall")
    }
    return {
        "summary": summary,
        "per_image": per_image,
    }


def train_and_evaluate_unet(
    train_images: list[str | Path],
    train_masks: list[str | Path],
    val_images: list[str | Path],
    val_masks: list[str | Path],
    output_dir: str | Path,
    seed: int = 11,
    epochs: int = 15,
    batch_size: int = 8,
    lr: float = 1e-3,
    size: tuple[int, int] = (512, 288),
    save_predictions: bool = False,
) -> dict[str, Any]:
    """Train SmallUNet for one fixed seed and evaluate on held-out real validation images."""
    set_deterministic_seed(seed)
    device = get_device()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    train_ds = OESegmentationDataset(train_images, train_masks, size=size, augment=True)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=min(batch_size, len(train_ds)),
        shuffle=True,
        drop_last=False,
        generator=generator,
    )

    model = SmallUNet(in_channels=3, base_channels=16).to(device)
    criterion = BCEDiceLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    t0 = time.perf_counter()
    epoch_losses: list[float] = []
    for _ in range(epochs):
        model.train()
        running = 0.0
        n_batches = 0
        for imgs, masks in train_loader:
            imgs = imgs.to(device)
            masks = masks.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()
            running += float(loss.item())
            n_batches += 1
        scheduler.step()
        epoch_losses.append(running / max(1, n_batches))
    train_time_s = time.perf_counter() - t0

    ckpt_path = out_path / f"unet_seed_{seed}.pt"
    torch.save(model.state_dict(), ckpt_path)

    pred_dir = (out_path / f"predictions_seed_{seed}") if save_predictions else None
    eval_res = evaluate_unet(
        model=model,
        val_images=val_images,
        val_masks=val_masks,
        size=size,
        device=device,
        save_predictions_dir=pred_dir,
    )

    report = {
        "seed": seed,
        "device": str(device),
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "size": list(size),
        "num_train": len(train_images),
        "num_val": len(val_images),
        "final_train_loss": round(epoch_losses[-1], 6),
        "train_time_s": round(train_time_s, 4),
        "checkpoint": str(ckpt_path),
        "val_metrics": eval_res["summary"],
        "per_image": eval_res["per_image"],
    }
    with open(out_path / f"eval_seed_{seed}.json", "w") as f:
        json.dump(report, f, indent=2)
    return report
