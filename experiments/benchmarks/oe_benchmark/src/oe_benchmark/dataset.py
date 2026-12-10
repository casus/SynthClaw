"""Selective download and preparation of the OE Dataset (real splits only)."""

from __future__ import annotations

import hashlib
import json
import os
import random
import tarfile
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

HF_BASE_URL = "https://huggingface.co/datasets/ABC-iRobotics/oe_dataset/resolve/main"

# In-domain OE real splits (white/grey tabletop matching oe_logo_demo.blend)
REAL_ARCHIVES = {
    "calibration": {
        "imgs": [f"{HF_BASE_URL}/real/imgs/train.tar.gz"],
        "masks": [f"{HF_BASE_URL}/real/masks/train.tar.gz"],
    },
    "validation": {
        "imgs": [f"{HF_BASE_URL}/real/imgs/val.tar.gz"],
        "masks": [f"{HF_BASE_URL}/real/masks/val.tar.gz"],
    },
}

IMAGE_EXTS = {".png", ".jpg", ".jpeg"}


def convert_instance_mask_to_binary(mask_img: Image.Image) -> Image.Image:
    """
    Convert an OE RGBA/RGB instance segmentation mask to a binary 8-bit mask (0 or 255).

    In the OE dataset, background pixels are black (0, 0, 0) (or transparent alpha == 0),
    and each OE logo instance is encoded with a distinct non-black color.
    """
    arr = np.array(mask_img)
    if arr.ndim == 2:
        fg = arr > 0
    elif arr.shape[2] == 4:
        rgb_nonzero = np.any(arr[:, :, :3] > 0, axis=-1)
        alpha_nonzero = arr[:, :, 3] > 0
        fg = rgb_nonzero & alpha_nonzero
    else:
        fg = np.any(arr[:, :, :3] > 0, axis=-1)

    binary = (fg.astype(np.uint8) * 255)
    return Image.fromarray(binary, mode="L")


def compute_mask_coverage(binary_mask_path: str | Path) -> float:
    """Return fraction of foreground pixels in a binary mask."""
    with Image.open(binary_mask_path) as img:
        arr = np.array(img.convert("L"))
    return float(np.mean(arr > 127))


def _download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp_path)
    tmp_path.replace(dest)
    return dest


def _extract_tar_gz(archive_path: Path, extract_dir: Path, prefix: str = "") -> list[Path]:
    extract_dir.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    with tarfile.open(archive_path, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            name = Path(member.name).name
            if name.startswith(".") or Path(name).suffix.lower() not in IMAGE_EXTS:
                continue
            out_path = extract_dir / f"{prefix}{name}"
            if not out_path.exists():
                f = tf.extractfile(member)
                if f is not None:
                    with open(out_path, "wb") as out_f:
                        out_f.write(f.read())
            extracted.append(out_path)
    return extracted


def _normalize_mask_stem(stem: str) -> str:
    for suffix in ("_annotation", "_mask"):
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare_real_split(
    data_dir: Path,
    split_name: str,
    max_samples: int,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Download and prepare either the 'calibration' (Real/train) or 'validation' (Real/val)
    split with paired RGB images and binary foreground masks.
    """
    if split_name not in REAL_ARCHIVES:
        raise ValueError(f"Unknown split '{split_name}'. Expected 'calibration' or 'validation'.")

    raw_dir = data_dir / "raw" / split_name
    raw_imgs_dir = raw_dir / "imgs"
    raw_masks_dir = raw_dir / "masks"

    for idx, url in enumerate(REAL_ARCHIVES[split_name]["imgs"]):
        archive = raw_dir / f"imgs_{idx}.tar.gz"
        _download_file(url, archive)
        _extract_tar_gz(archive, raw_imgs_dir, prefix=f"p{idx}_")

    for idx, url in enumerate(REAL_ARCHIVES[split_name]["masks"]):
        archive = raw_dir / f"masks_{idx}.tar.gz"
        _download_file(url, archive)
        _extract_tar_gz(archive, raw_masks_dir, prefix=f"p{idx}_")

    img_by_stem = {
        p.stem: p for p in sorted(raw_imgs_dir.iterdir())
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS and p.stem.startswith("p")
    }
    mask_by_stem = {
        _normalize_mask_stem(p.stem): p for p in sorted(raw_masks_dir.iterdir())
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS and p.stem.startswith("p")
    }

    common_stems = sorted(set(img_by_stem.keys()) & set(mask_by_stem.keys()))
    if not common_stems:
        raise RuntimeError(f"No matched image/mask pairs found in {raw_dir}")

    rng = random.Random(seed)
    if len(common_stems) > max_samples:
        selected_stems = sorted(rng.sample(common_stems, max_samples))
    else:
        selected_stems = common_stems

    split_dir = data_dir / split_name
    out_imgs_dir = split_dir / "images"
    out_masks_dir = split_dir / "masks"
    out_imgs_dir.mkdir(parents=True, exist_ok=True)
    out_masks_dir.mkdir(parents=True, exist_ok=True)

    records = []
    coverages = []
    for stem in selected_stems:
        src_img = img_by_stem[stem]
        src_mask = mask_by_stem[stem]

        dst_img = out_imgs_dir / f"{stem}{src_img.suffix.lower()}"
        dst_mask = out_masks_dir / f"{stem}.png"

        if not dst_img.exists():
            dst_img.write_bytes(src_img.read_bytes())

        with Image.open(src_mask) as m_img:
            bin_mask = convert_instance_mask_to_binary(m_img)
            bin_mask.save(dst_mask)

        cov = compute_mask_coverage(dst_mask)
        coverages.append(cov)
        records.append({
            "id": stem,
            "image": str(dst_img.relative_to(data_dir)),
            "mask": str(dst_mask.relative_to(data_dir)),
            "mask_coverage": round(cov, 6),
        })

    manifest = {
        "split": split_name,
        "seed": seed,
        "total_available_pairs": len(common_stems),
        "selected_count": len(records),
        "mask_coverage_stats": {
            "min": float(np.min(coverages)),
            "max": float(np.max(coverages)),
            "mean": float(np.mean(coverages)),
            "std": float(np.std(coverages)),
        },
        "items": records,
    }

    manifest_path = data_dir / f"{split_name}_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    return manifest


def load_split_paths(data_dir: str | Path, split_name: str) -> tuple[list[Path], list[Path]]:
    """Load ordered (image_paths, mask_paths) from a versioned split manifest."""
    data_path = Path(data_dir)
    manifest_path = data_path / f"{split_name}_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}. Run scripts/prepare_dataset.py first.")
    with open(manifest_path, "r") as f:
        manifest = json.load(f)
    images = [data_path / item["image"] for item in manifest["items"]]
    masks = [data_path / item["mask"] for item in manifest["items"]]
    return images, masks
