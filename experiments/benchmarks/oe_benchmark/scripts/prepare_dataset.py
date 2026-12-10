#!/usr/bin/env python3
"""Selectively download and prepare OE Dataset real calibration and validation subsets."""

import argparse
import json
from pathlib import Path
import sys

BENCHMARK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARK_ROOT / "src"))

from oe_benchmark.dataset import prepare_real_split


def main():
    parser = argparse.ArgumentParser(description="Prepare OE Dataset real calibration & validation subsets.")
    parser.add_argument("--data-dir", type=Path, default=BENCHMARK_ROOT / "data")
    parser.add_argument("--calibration-count", type=int, default=64)
    parser.add_argument("--validation-count", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"[OE Dataset] Preparing calibration split (Real/train, up to {args.calibration_count} images)...")
    cal = prepare_real_split(args.data_dir, "calibration", args.calibration_count, seed=args.seed)
    print(
        f"  -> Selected {cal['selected_count']}/{cal['total_available_pairs']} pairs. "
        f"Mask coverage mean={cal['mask_coverage_stats']['mean']:.4f} "
        f"[{cal['mask_coverage_stats']['min']:.4f}, {cal['mask_coverage_stats']['max']:.4f}]"
    )

    print(f"[OE Dataset] Preparing validation split (Real/val, up to {args.validation_count} images)...")
    val = prepare_real_split(args.data_dir, "validation", args.validation_count, seed=args.seed)
    print(
        f"  -> Selected {val['selected_count']}/{val['total_available_pairs']} pairs. "
        f"Mask coverage mean={val['mask_coverage_stats']['mean']:.4f} "
        f"[{val['mask_coverage_stats']['min']:.4f}, {val['mask_coverage_stats']['max']:.4f}]"
    )

    # Assert strict disjointness between calibration and validation IDs
    cal_ids = {item["id"] for item in cal["items"]}
    val_ids = {item["id"] for item in val["items"]}
    overlap = cal_ids & val_ids
    if overlap:
        raise RuntimeError(f"Data leakage detected! Overlapping IDs: {overlap}")
    print("[OE Dataset] Verified strict separation between calibration and validation splits.")


if __name__ == "__main__":
    main()
