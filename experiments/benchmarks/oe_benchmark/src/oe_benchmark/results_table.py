"""Quantitative results table generator for experiments/benchmarks/oe_benchmark/results/."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def _mean_std_ci95(values: list[float]) -> tuple[float | None, float | None, float | None]:
    if not values:
        return None, None, None
    arr = np.array(values, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    ci95 = 1.96 * std / math.sqrt(len(arr)) if len(arr) > 1 else 0.0
    return mean, std, ci95


def aggregate_condition_runs(condition_name: str, run_summaries: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate repeated independent runs for a single condition (default, random, scripted, llm)."""
    n_total = len(run_summaries)
    successful = [r for r in run_summaries if r.get("completed")]
    n_success = len(successful)
    improved = [r for r in successful if r.get("improved_over_initial")]

    init_dnf = [float(r["initial_dnf"]) for r in successful if r.get("initial_dnf") is not None]
    final_dnf = [float(r["final_dnf"]) for r in successful if r.get("final_dnf") is not None]
    delta_dnf = [float(r["dnf_improvement"]) for r in successful if r.get("dnf_improvement") is not None]
    final_dh = [float(r["final_dh"]) for r in successful if r.get("final_dh") is not None]
    wall_times = [float(r["wall_time_s"]) for r in run_summaries if r.get("wall_time_s") is not None]
    render_times = [float(r["render_time_s"]) for r in run_summaries if r.get("render_time_s") is not None]
    eval_times = [float(r["eval_time_s"]) for r in run_summaries if r.get("eval_time_s") is not None]
    costs = [float(r.get("estimated_cost_usd", 0.0)) for r in run_summaries]

    mean_init, std_init, _ = _mean_std_ci95(init_dnf)
    mean_final, std_final, ci95_final = _mean_std_ci95(final_dnf)
    mean_imp, std_imp, ci95_imp = _mean_std_ci95(delta_dnf)
    mean_dh, std_dh, _ = _mean_std_ci95(final_dh)
    mean_wall, std_wall, _ = _mean_std_ci95(wall_times)
    mean_render, _, _ = _mean_std_ci95(render_times)
    mean_eval, _, _ = _mean_std_ci95(eval_times)

    # Identify representative (median-performing) successful run
    median_run_id = None
    median_parameters = None
    if successful:
        ordered = sorted(successful, key=lambda r: float(r["final_dnf"]))
        med = ordered[len(ordered) // 2]
        median_run_id = med.get("run_id")
        median_parameters = med.get("best_parameters")

    return {
        "method": condition_name,
        "runs_total": n_total,
        "runs_successful": n_success,
        "completion_rate": (n_success / n_total) if n_total else 0.0,
        "improvement_rate": (len(improved) / n_success) if n_success else 0.0,
        "initial_dnf_mean": mean_init,
        "initial_dnf_std": std_init,
        "final_dnf_mean": mean_final,
        "final_dnf_std": std_final,
        "final_dnf_ci95": ci95_final,
        "dnf_improvement_mean": mean_imp,
        "dnf_improvement_std": std_imp,
        "dnf_improvement_ci95": ci95_imp,
        "final_dh_mean": mean_dh,
        "final_dh_std": std_dh,
        "kid": None,
        "dice_mean": None,
        "dice_std": None,
        "iou_mean": None,
        "iou_std": None,
        "runtime_mean_s": mean_wall,
        "runtime_std_s": std_wall,
        "render_time_mean_s": mean_render,
        "eval_time_mean_s": mean_eval,
        "total_images_rendered": int(sum(r.get("images_rendered", 0) for r in run_summaries)),
        "total_cost_usd": float(sum(costs)),
        "median_run_id": median_run_id,
        "median_parameters": median_parameters,
    }


def _fmt(val: float | None, std: float | None = None, digits: int = 4) -> str:
    if val is None:
        return "–"
    if std is not None:
        return f"{val:.{digits}f} ± {std:.{digits}f}"
    return f"{val:.{digits}f}"


def write_results_tables(
    results_dir: str | Path,
    condition_aggregates: dict[str, dict[str, Any]],
    metadata: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """
    Persist quantitative benchmark results to:
      - results/summary.json
      - results/summary.csv
      - results/summary.md
    Merging with any previously recorded conditions in summary.json so running
    random, scripted, and llm separately accumulates a unified comparison table.
    """
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "summary.json"
    merged: dict[str, Any] = {"metadata": {}, "conditions": {}}
    if json_path.exists():
        try:
            with open(json_path, "r") as f:
                existing = json.load(f)
            if isinstance(existing, dict) and "conditions" in existing:
                merged = existing
        except Exception:
            pass

    if metadata:
        merged["metadata"].update(metadata)
    merged["conditions"].update(condition_aggregates)

    with open(json_path, "w") as f:
        json.dump(merged, f, indent=2)

    # Write CSV
    csv_path = out_dir / "summary.csv"
    fieldnames = [
        "method",
        "runs_total",
        "runs_successful",
        "completion_rate",
        "improvement_rate",
        "initial_dnf_mean",
        "final_dnf_mean",
        "final_dnf_std",
        "final_dnf_ci95",
        "dnf_improvement_mean",
        "final_dh_mean",
        "final_dh_std",
        "kid",
        "dice_mean",
        "dice_std",
        "iou_mean",
        "iou_std",
        "runtime_mean_s",
        "render_time_mean_s",
        "eval_time_mean_s",
        "total_images_rendered",
        "total_cost_usd",
        "median_run_id",
    ]
    rows = list(merged["conditions"].values())
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    # Write Markdown table
    md_path = out_dir / "summary.md"
    lines = [
        "# SynthClaw OE Benchmark — Quantitative Results",
        "",
    ]
    if merged.get("metadata"):
        meta = merged["metadata"]
        lines.append(
            f"- **Engine:** `{meta.get('engine', 'EEVEE')}` | "
            f"**Resolution:** `{meta.get('resolution', '640x360')}` | "
            f"**Probe images/candidate:** `{meta.get('probe_images', 4)}` | "
            f"**Max candidates/run:** `{meta.get('max_candidates', 4)}` | "
            f"**Calibration images:** `{meta.get('calibration_images', '?')}`"
        )
        lines.append("")

    lines.extend([
        "| Method | Runs | Completion Rate | Improved Rate | $dN_f$ ↓ | $\\Delta dN_f$ ↑ | $dH$ ↓ | KID ↓ | Dice ↑ | IoU ↑ | Runtime / Run (s) | Cost (USD) |",
        "|--------|------|-----------------|---------------|----------|------------------|--------|-------|--------|-------|-------------------|------------|",
    ])
    for row in rows:
        comp_str = f"{row['completion_rate'] * 100:.0f}% ({row['runs_successful']}/{row['runs_total']})"
        imp_str = f"{row['improvement_rate'] * 100:.0f}%"
        dnf_str = _fmt(row["final_dnf_mean"], row["final_dnf_std"], 4)
        imp_dnf_str = _fmt(row["dnf_improvement_mean"], row["dnf_improvement_std"], 4)
        dh_str = _fmt(row["final_dh_mean"], row["final_dh_std"], 4)
        kid_str = _fmt(row.get("kid"), None, 4)
        dice_str = _fmt(row.get("dice_mean"), row.get("dice_std"), 4)
        iou_str = _fmt(row.get("iou_mean"), row.get("iou_std"), 4)
        rt_str = _fmt(row["runtime_mean_s"], row["runtime_std_s"], 2)
        cost_str = f"${row['total_cost_usd']:.4f}" if row.get("total_cost_usd", 0.0) > 0 else "$0.0000"
        lines.append(
            f"| {row['method']} | {row['runs_total']} | {comp_str} | {imp_str} | "
            f"{dnf_str} | {imp_dnf_str} | {dh_str} | {kid_str} | {dice_str} | {iou_str} | {rt_str} | {cost_str} |"
        )

    lines.append("")
    lines.append("*All $dN_f$ and $dH$ values are reported as mean ± std across independent runs. "
                 "Lower $dN_f$ and $dH$ indicate closer distributional match to real OE calibration photographs.*")
    lines.append("")

    md_path.write_text("\n".join(lines))
    return {"json": json_path, "csv": csv_path, "md": md_path}


def update_condition_downstream_metrics(
    results_dir: str | Path,
    condition_name: str,
    kid: float | None = None,
    dice_mean: float | None = None,
    dice_std: float | None = None,
    iou_mean: float | None = None,
    iou_std: float | None = None,
) -> dict[str, Path]:
    """Update KID, Dice, and IoU for an existing (or new) condition in summary.{json,csv,md}."""
    out_dir = Path(results_dir)
    json_path = out_dir / "summary.json"
    existing_conditions: dict[str, dict[str, Any]] = {}
    meta: dict[str, Any] = {}

    if json_path.exists():
        with open(json_path, "r") as f:
            data = json.load(f)
        existing_conditions = data.get("conditions", {})
        meta = data.get("metadata", {})

    row = existing_conditions.get(
        condition_name,
        {
            "method": condition_name,
            "runs_total": 0,
            "runs_successful": 0,
            "completion_rate": 0.0,
            "improvement_rate": 0.0,
            "initial_dnf_mean": None,
            "initial_dnf_std": None,
            "final_dnf_mean": None,
            "final_dnf_std": None,
            "final_dnf_ci95": None,
            "dnf_improvement_mean": None,
            "dnf_improvement_std": None,
            "dnf_improvement_ci95": None,
            "final_dh_mean": None,
            "final_dh_std": None,
            "kid": None,
            "dice_mean": None,
            "dice_std": None,
            "iou_mean": None,
            "iou_std": None,
            "runtime_mean_s": None,
            "runtime_std_s": None,
            "render_time_mean_s": None,
            "eval_time_mean_s": None,
            "total_images_rendered": 0,
            "total_cost_usd": 0.0,
            "median_run_id": None,
            "median_parameters": None,
        },
    )

    if kid is not None:
        row["kid"] = float(kid)
    if dice_mean is not None:
        row["dice_mean"] = float(dice_mean)
    if dice_std is not None:
        row["dice_std"] = float(dice_std)
    if iou_mean is not None:
        row["iou_mean"] = float(iou_mean)
    if iou_std is not None:
        row["iou_std"] = float(iou_std)

    return write_results_tables(out_dir, {condition_name: row}, metadata=meta)
