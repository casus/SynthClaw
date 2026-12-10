"""Distribution-level image-quality evaluator and validity guards for the OE Benchmark."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from oe_benchmark.mask_export import mask_coverage


def _compute_image_stats(image_paths: list[str | Path]) -> dict[str, float]:
    """Compute mean brightness and contrast (pixel std) across a set of images."""
    means = []
    stds = []
    for p in image_paths:
        with Image.open(p) as img:
            arr = np.array(img.convert("RGB"), dtype=np.float32)
        means.append(float(arr.mean()))
        stds.append(float(arr.std()))
    return {
        "brightness_mean": float(np.mean(means)),
        "brightness_min": float(np.min(means)),
        "brightness_max": float(np.max(means)),
        "contrast_std_mean": float(np.mean(stds)),
        "contrast_std_min": float(np.min(stds)),
    }


def compute_collection_metrics(
    image_paths: list[str | Path],
    eval_size: tuple[int, int] = (640, 360),
) -> dict[str, Any]:
    """
    Compute GraNatPy mean Naturalness and dataset-wide Shannon entropy for an image collection.
    All images are resized to eval_size (width, height) so real (1920x1080) and synthetic
    (640x360) collections are compared at identical spatial resolution.
    """
    import granatpy

    valid_paths = [str(Path(p).resolve()) for p in image_paths if Path(p).exists()]
    if not valid_paths:
        raise ValueError("No valid image paths provided.")

    entropy = float(granatpy.dataset_entropy(valid_paths, size=eval_size))

    nf_scores = []
    for p in valid_paths:
        with Image.open(p) as img:
            rgb = img.convert("RGB")
            if rgb.size != eval_size:
                rgb = rgb.resize(eval_size, Image.Resampling.BILINEAR)
            arr = np.array(rgb)
        _, nfs, _, _, _ = granatpy.naturalize_rgb_image(arr)
        nf_scores.append(float(np.mean(nfs)))

    stats = _compute_image_stats(valid_paths)
    return {
        "num_images": len(valid_paths),
        "eval_size": list(eval_size),
        "naturalness_mean": float(np.mean(nf_scores)),
        "naturalness_std": float(np.std(nf_scores)),
        "entropy": entropy,
        **stats,
    }


def load_or_compute_reference_metrics(
    real_image_paths: list[str | Path],
    cache_path: str | Path | None = None,
) -> dict[str, Any]:
    """Compute (or load cached) reference distribution metrics for the real calibration subset."""
    if cache_path is not None and Path(cache_path).exists():
        with open(cache_path, "r") as f:
            cached = json.load(f)
        if cached.get("num_images") == len(real_image_paths):
            return cached

    ref = compute_collection_metrics(real_image_paths)
    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "w") as f:
            json.dump(ref, f, indent=2)
    return ref


def check_candidate_validity(
    synthetic_images: list[str | Path],
    synthetic_masks: list[str | Path] | None,
    reference_metrics: dict[str, Any],
    validity_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Guard against degenerate renders / metric hacking:
      - Non-empty valid images
      - Contrast above min_std
      - Brightness within calibration range +/- margin
      - Foreground mask coverage within permitted bounds
    """
    cfg = validity_cfg or {}
    min_cov = float(cfg.get("min_mask_coverage", 0.005))
    max_cov = float(cfg.get("max_mask_coverage", 0.50))
    min_std = float(cfg.get("min_std", 5.0))
    brightness_margin = float(cfg.get("brightness_margin", 60.0))

    reasons: list[str] = []
    if not synthetic_images:
        return {"valid": False, "reasons": ["No synthetic images provided."]}

    for p in synthetic_images:
        path = Path(p)
        if not path.exists() or path.stat().st_size == 0:
            reasons.append(f"Missing or empty image: {path.name}")

    if reasons:
        return {"valid": False, "reasons": reasons}

    stats = _compute_image_stats(synthetic_images)
    if stats["contrast_std_min"] < min_std:
        reasons.append(
            f"Degenerate contrast: min std={stats['contrast_std_min']:.2f} < {min_std}"
        )

    ref_min_b = reference_metrics.get("brightness_min", 0.0) - brightness_margin
    ref_max_b = reference_metrics.get("brightness_max", 255.0) + brightness_margin
    if not (ref_min_b <= stats["brightness_mean"] <= ref_max_b):
        reasons.append(
            f"Mean brightness {stats['brightness_mean']:.1f} outside allowed range "
            f"[{ref_min_b:.1f}, {ref_max_b:.1f}]"
        )

    mask_cov_mean = None
    if synthetic_masks:
        covs = [mask_coverage(m) for m in synthetic_masks]
        mask_cov_mean = float(np.mean(covs))
        if mask_cov_mean < min_cov or mask_cov_mean > max_cov:
            reasons.append(
                f"Mean mask coverage {mask_cov_mean:.4f} outside [{min_cov}, {max_cov}]"
            )

    return {
        "valid": len(reasons) == 0,
        "reasons": reasons,
        "brightness_mean": round(stats["brightness_mean"], 4),
        "contrast_std_mean": round(stats["contrast_std_mean"], 4),
        "mask_coverage_mean": round(mask_cov_mean, 6) if mask_cov_mean is not None else None,
    }


def evaluate_image_distribution(
    real_images: list[str | Path],
    synthetic_images: list[str | Path],
    synthetic_masks: list[str | Path] | None = None,
    metrics: list[str] | None = None,
    reference_metrics: dict[str, Any] | None = None,
    validity_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Evaluate distributional similarity between a real calibration collection and a
    synthetic candidate collection.
    """
    t0 = time.perf_counter()
    metric_set = set(metrics or ["naturalness", "entropy"])

    ref = reference_metrics or compute_collection_metrics(real_images)
    validity = check_candidate_validity(
        synthetic_images=synthetic_images,
        synthetic_masks=synthetic_masks,
        reference_metrics=ref,
        validity_cfg=validity_cfg,
    )

    if not validity["valid"]:
        return {
            "status": "invalid",
            "valid": False,
            "validity": validity,
            "eval_time_s": round(time.perf_counter() - t0, 4),
        }

    synth = compute_collection_metrics(synthetic_images)
    result: dict[str, Any] = {
        "status": "success",
        "valid": True,
        "validity": validity,
        "num_real": ref["num_images"],
        "num_synthetic": synth["num_images"],
    }

    if "naturalness" in metric_set:
        nf_r = float(ref["naturalness_mean"])
        nf_s = float(synth["naturalness_mean"])
        result["naturalness_real"] = nf_r
        result["naturalness_synthetic"] = nf_s
        result["naturalness_difference"] = abs(nf_r - nf_s)

    if "entropy" in metric_set:
        h_r = float(ref["entropy"])
        h_s = float(synth["entropy"])
        result["entropy_real"] = h_r
        result["entropy_synthetic"] = h_s
        result["entropy_difference"] = abs(h_r - h_s)

    result["brightness_real"] = round(float(ref.get("brightness_mean", 0.0)), 2)
    result["brightness_synthetic"] = round(float(synth.get("brightness_mean", 0.0)), 2)
    result["contrast_real"] = round(float(ref.get("contrast_std_mean", 0.0)), 2)
    result["contrast_synthetic"] = round(float(synth.get("contrast_std_mean", 0.0)), 2)

    result["eval_time_s"] = round(time.perf_counter() - t0, 4)
    return result
