"""Independent KID computation and paired bootstrap statistical comparisons."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn as nn


def paired_bootstrap_ci(
    scores_a: list[float] | np.ndarray,
    scores_b: list[float] | np.ndarray,
    n_bootstrap: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, float]:
    """
    Compute paired bootstrap confidence interval for mean(scores_a - scores_b).
    Positive delta means condition A outperforms condition B.
    """
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.shape != b.shape or len(a) == 0:
        raise ValueError(f"Mismatched or empty paired arrays: {a.shape} vs {b.shape}")

    diffs = a - b
    n = len(diffs)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    boot_means = diffs[idx].mean(axis=1)

    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    p_positive = float(np.mean(boot_means > 0.0))
    return {
        "mean_diff": float(np.mean(diffs)),
        "ci_low": lo,
        "ci_high": hi,
        "p_greater_than_zero": p_positive,
        "n_images": int(n),
        "n_bootstrap": int(n_bootstrap),
    }


def _extract_inception_features(
    image_paths: list[str | Path],
    batch_size: int = 16,
    device: torch.device | None = None,
) -> np.ndarray:
    """Extract 2048-D InceptionV3 pool features using torchvision pretrained weights."""
    from torchvision import models, transforms
    from oe_benchmark.segmentation import get_device

    dev = device or get_device()

    weights = models.Inception_V3_Weights.DEFAULT
    model = models.inception_v3(weights=weights, transform_input=False)
    model.fc = nn.Identity()
    model.aux_logits = False
    model.eval().to(dev)

    preprocess = transforms.Compose([
        transforms.Resize((299, 299)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    feats = []
    with torch.no_grad():
        for start in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[start : start + batch_size]
            tensors = []
            for p in batch_paths:
                with Image.open(p) as img:
                    tensors.append(preprocess(img.convert("RGB")))
            batch = torch.stack(tensors).to(dev)
            out = model(batch).cpu().numpy()
            feats.append(out)
    return np.concatenate(feats, axis=0)


def compute_kid(
    real_images: list[str | Path],
    synthetic_images: list[str | Path],
    subset_size: int = 50,
    n_subsets: int = 50,
    seed: int = 42,
) -> dict[str, float]:
    """
    Compute unbiased Kernel Inception Distance (KID, Bińkowski et al. 2018)
    with cubic polynomial kernel k(x, y) = (x^T y / d + 1)^3.
    """
    feats_r = _extract_inception_features(real_images)
    feats_s = _extract_inception_features(synthetic_images)

    m = min(subset_size, len(feats_r), len(feats_s))
    d = float(feats_r.shape[1])
    rng = np.random.default_rng(seed)

    def poly_kernel(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return (x @ y.T / d + 1.0) ** 3

    kid_values = []
    for _ in range(n_subsets):
        idx_r = rng.choice(len(feats_r), size=m, replace=False)
        idx_s = rng.choice(len(feats_s), size=m, replace=False)
        x = feats_r[idx_r]
        y = feats_s[idx_s]

        k_xx = poly_kernel(x, x)
        k_yy = poly_kernel(y, y)
        k_xy = poly_kernel(x, y)

        sum_xx = (np.sum(k_xx) - np.trace(k_xx)) / (m * (m - 1))
        sum_yy = (np.sum(k_yy) - np.trace(k_yy)) / (m * (m - 1))
        sum_xy = np.mean(k_xy)
        kid_values.append(float(sum_xx + sum_yy - 2.0 * sum_xy))

    return {
        "kid_mean": float(np.mean(kid_values)),
        "kid_std": float(np.std(kid_values, ddof=1)) if len(kid_values) > 1 else 0.0,
        "subset_size": int(m),
        "n_subsets": int(n_subsets),
    }
