#!/usr/bin/env python3
"""
Stage 7: Downstream binary foreground segmentation (SmallUNet) + independent KID evaluation.

Runs:
  1. Real-only training sanity check (Real/train calibration -> Real/val)
  2. 3-seed SmallUNet training on each 128-image synthetic dataset (Default, Random search, Agentic, etc.)
  3. Evaluation on identical held-out Real/validation images (Dice, IoU, Precision, Recall)
  4. Paired bootstrap 95% CIs comparing each condition against Default and Random search
  5. Independent InceptionV3 KID between Real/calibration and each 128-image synthetic dataset
  6. Updates experiments/benchmarks/oe_benchmark/results/summary.{md,csv,json}
     and writes results/downstream_segmentation.md & .json.
"""

import argparse
import json
from pathlib import Path
import sys
import numpy as np

BENCHMARK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARK_ROOT / "src"))

from oe_benchmark.dataset import load_split_paths
from oe_benchmark.evaluation import compute_kid, paired_bootstrap_ci
from oe_benchmark.experiment import load_experiment_config
from oe_benchmark.results_table import update_condition_downstream_metrics
from oe_benchmark.segmentation import train_and_evaluate_unet


def _collect_dataset_pairs(dataset_dir: Path) -> tuple[list[Path], list[Path]]:
    mask_dir = dataset_dir / "masks"
    imgs = sorted(
        [p for p in dataset_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png"],
        key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem,
    )
    pairs_i, pairs_m = [], []
    for img_p in imgs:
        m_p = mask_dir / img_p.name
        if m_p.exists():
            pairs_i.append(img_p)
            pairs_m.append(m_p)
    return pairs_i, pairs_m


def _mean_per_image_scores(seed_reports: list[dict], metric: str) -> np.ndarray:
    """Average per-image metric across training seeds for paired image-level bootstrap."""
    mat = np.array([[img[metric] for img in rep["per_image"]] for rep in seed_reports], dtype=np.float64)
    return mat.mean(axis=0)


def main():
    parser = argparse.ArgumentParser(description="Train U-Net and evaluate downstream CV utility + KID.")
    parser.add_argument("--config", type=Path, default=BENCHMARK_ROOT / "configs" / "experiment.yaml")
    parser.add_argument("--datasets-manifest", type=Path, default=BENCHMARK_ROOT / "runs" / "final_datasets" / "datasets_manifest.json")
    parser.add_argument("--output-dir", type=Path, default=BENCHMARK_ROOT / "runs" / "segmentation")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--skip-kid", action="store_true")
    args = parser.parse_args()

    cfg, root = load_experiment_config(args.config)
    data_dir = root / cfg["paths"]["data_dir"]
    results_dir = root / cfg["paths"]["results_dir"]
    eval_cfg = cfg["evaluation"]

    epochs = args.epochs if args.epochs is not None else int(eval_cfg.get("training_epochs", 15))
    seeds = [int(s) for s in eval_cfg.get("training_seeds", [11, 22, 33])]

    real_cal_imgs, real_cal_masks = load_split_paths(data_dir, "calibration")
    real_val_imgs, real_val_masks = load_split_paths(data_dir, "validation")

    with open(args.datasets_manifest, "r") as f:
        ds_manifest = json.load(f)

    all_conditions: dict[str, dict] = {}

    # 1. Real-only sanity check (trained on Real/train calibration, evaluated on Real/validation)
    print(f"\n=== [Sanity Check] Real-only U-Net ({len(real_cal_imgs)} train -> {len(real_val_imgs)} val, {epochs} epochs) ===")
    real_reports = []
    for idx, seed in enumerate(seeds):
        rep = train_and_evaluate_unet(
            train_images=real_cal_imgs,
            train_masks=real_cal_masks,
            val_images=real_val_imgs,
            val_masks=real_val_masks,
            output_dir=args.output_dir / "real_reference",
            seed=seed,
            epochs=epochs,
            save_predictions=(idx == 0),
        )
        real_reports.append(rep)
        print(f"  seed={seed}: Dice={rep['val_metrics']['dice']:.4f}, IoU={rep['val_metrics']['iou']:.4f} ({rep['train_time_s']:.1f}s)")

    all_conditions["Real-only (reference)"] = {
        "kid": None,
        "dice_mean": float(np.mean([r["val_metrics"]["dice"] for r in real_reports])),
        "dice_std": float(np.std([r["val_metrics"]["dice"] for r in real_reports], ddof=1)),
        "iou_mean": float(np.mean([r["val_metrics"]["iou"] for r in real_reports])),
        "iou_std": float(np.std([r["val_metrics"]["iou"] for r in real_reports], ddof=1)),
        "precision_mean": float(np.mean([r["val_metrics"]["precision"] for r in real_reports])),
        "recall_mean": float(np.mean([r["val_metrics"]["recall"] for r in real_reports])),
        "per_image_dice": _mean_per_image_scores(real_reports, "dice").tolist(),
        "per_image_iou": _mean_per_image_scores(real_reports, "iou").tolist(),
    }

    # 2. Synthetic conditions
    for cond_name, ds_info in ds_manifest.items():
        ds_dir = Path(ds_info["output_dir"])
        slug = ds_info["slug"]
        train_imgs, train_masks = _collect_dataset_pairs(ds_dir)
        print(f"\n=== [Synthetic] {cond_name} ({len(train_imgs)} train -> {len(real_val_imgs)} real val) ===")

        kid_val = None
        if not args.skip_kid:
            kid_res = compute_kid(real_cal_imgs, train_imgs)
            kid_val = kid_res["kid_mean"]
            print(f"  KID (InceptionV3): {kid_val:.6f} ± {kid_res['kid_std']:.6f}")

        seed_reports = []
        for idx, seed in enumerate(seeds):
            rep = train_and_evaluate_unet(
                train_images=train_imgs,
                train_masks=train_masks,
                val_images=real_val_imgs,
                val_masks=real_val_masks,
                output_dir=args.output_dir / slug,
                seed=seed,
                epochs=epochs,
                save_predictions=(idx == 0),
            )
            seed_reports.append(rep)
            print(f"  seed={seed}: Dice={rep['val_metrics']['dice']:.4f}, IoU={rep['val_metrics']['iou']:.4f} ({rep['train_time_s']:.1f}s)")

        dice_vals = [r["val_metrics"]["dice"] for r in seed_reports]
        iou_vals = [r["val_metrics"]["iou"] for r in seed_reports]
        prec_vals = [r["val_metrics"]["precision"] for r in seed_reports]
        rec_vals = [r["val_metrics"]["recall"] for r in seed_reports]

        dice_mean = float(np.mean(dice_vals))
        dice_std = float(np.std(dice_vals, ddof=1)) if len(dice_vals) > 1 else 0.0
        iou_mean = float(np.mean(iou_vals))
        iou_std = float(np.std(iou_vals, ddof=1)) if len(iou_vals) > 1 else 0.0

        all_conditions[cond_name] = {
            "kid": kid_val,
            "dice_mean": dice_mean,
            "dice_std": dice_std,
            "iou_mean": iou_mean,
            "iou_std": iou_std,
            "precision_mean": float(np.mean(prec_vals)),
            "recall_mean": float(np.mean(rec_vals)),
            "per_image_dice": _mean_per_image_scores(seed_reports, "dice").tolist(),
            "per_image_iou": _mean_per_image_scores(seed_reports, "iou").tolist(),
        }

        update_condition_downstream_metrics(
            results_dir=results_dir,
            condition_name=cond_name,
            kid=kid_val,
            dice_mean=dice_mean,
            dice_std=dice_std,
            iou_mean=iou_mean,
            iou_std=iou_std,
        )

    # 3. Paired bootstrap comparisons vs Default and Random search
    comparisons = {}
    for baseline in ("Default", "Random search"):
        if baseline not in all_conditions:
            continue
        for cond_name, stats in all_conditions.items():
            if cond_name in (baseline, "Real-only (reference)"):
                continue
            key = f"{cond_name} vs {baseline}"
            comparisons[key] = {
                "delta_dice": paired_bootstrap_ci(stats["per_image_dice"], all_conditions[baseline]["per_image_dice"]),
                "delta_iou": paired_bootstrap_ci(stats["per_image_iou"], all_conditions[baseline]["per_image_iou"]),
            }

    downstream_report = {
        "eval_images": len(real_val_imgs),
        "training_epochs": epochs,
        "training_seeds": seeds,
        "conditions": all_conditions,
        "paired_bootstrap": comparisons,
    }

    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "downstream_segmentation.json", "w") as f:
        json.dump(downstream_report, f, indent=2)

    # Write clean Markdown summary of downstream segmentation + paired bootstrap CIs
    md_lines = [
        "# Downstream Binary Foreground Segmentation Results (Held-Out Real OE Validation)",
        "",
        f"- **Model:** 3-level SmallUNet (16/32/64 ch, 512×288, BCE+Dice, Adam lr=1e-3, {epochs} epochs)",
        f"- **Training seeds:** `{seeds}` | **Held-out real validation images:** `{len(real_val_imgs)}`",
        "",
        "| Condition | KID ↓ | Dice ↑ | IoU ↑ | Precision | Recall |",
        "|-----------|-------|--------|-------|-----------|--------|",
    ]
    for cname, st in all_conditions.items():
        kid_s = f"{st['kid']:.5f}" if st["kid"] is not None else "–"
        md_lines.append(
            f"| {cname} | {kid_s} | {st['dice_mean']:.4f} ± {st['dice_std']:.4f} | "
            f"{st['iou_mean']:.4f} ± {st['iou_std']:.4f} | {st['precision_mean']:.4f} | {st['recall_mean']:.4f} |"
        )

    if comparisons:
        md_lines.extend([
            "",
            "## Paired Bootstrap 95% Confidence Intervals (Image-Level)",
            "",
            "| Comparison | $\\Delta$Dice (95% CI) | $\\Delta$IoU (95% CI) | P($\\Delta$Dice > 0) |",
            "|------------|----------------------|---------------------|---------------------|",
        ])
        for comp_name, cdata in comparisons.items():
            dd = cdata["delta_dice"]
            di = cdata["delta_iou"]
            md_lines.append(
                f"| {comp_name} | {dd['mean_diff']:+.4f} [{dd['ci_low']:+.4f}, {dd['ci_high']:+.4f}] | "
                f"{di['mean_diff']:+.4f} [{di['ci_low']:+.4f}, {di['ci_high']:+.4f}] | {dd['p_greater_than_zero']:.3f} |"
            )

    (results_dir / "downstream_segmentation.md").write_text("\n".join(md_lines) + "\n")
    print(f"\n[Stage 7] Updated {results_dir / 'summary.md'} and wrote {results_dir / 'downstream_segmentation.md'}")


if __name__ == "__main__":
    main()
