"""Binary mask verification and normalization utilities."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image


def load_binary_mask(mask_path: str | Path, threshold: int = 127) -> np.ndarray:
    """Load a mask PNG as a boolean 2D array (H, W)."""
    with Image.open(mask_path) as img:
        arr = np.array(img.convert("L"))
    return arr > threshold


def mask_coverage(mask_path: str | Path, threshold: int = 127) -> float:
    """Return foreground pixel fraction in [0.0, 1.0]."""
    return float(np.mean(load_binary_mask(mask_path, threshold=threshold)))


def verify_masks_invariant(
    masks_a: list[str | Path],
    masks_b: list[str | Path],
    threshold: int = 127,
) -> tuple[bool, float]:
    """
    Verify two sets of binary masks are pixel-identical.
    Returns (all_equal, max_mismatch_fraction).
    """
    if len(masks_a) != len(masks_b) or not masks_a:
        return False, 1.0

    max_diff = 0.0
    for pa, pb in zip(masks_a, masks_b):
        ma = load_binary_mask(pa, threshold=threshold)
        mb = load_binary_mask(pb, threshold=threshold)
        if ma.shape != mb.shape:
            return False, 1.0
        diff = float(np.mean(ma != mb))
        if diff > max_diff:
            max_diff = diff
    return max_diff == 0.0, max_diff
