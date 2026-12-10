#!/usr/bin/env python3
"""Generate publication-style multi-panel SVG summary figure from benchmark results."""

import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BENCHMARK_ROOT = Path(__file__).resolve().parents[1]


def _short_label(name: str) -> str:
    if name.startswith("Agentic (") and name.endswith(")"):
        inner = name[len("Agentic (") : -1].split(":", 1)[-1]
        return f"Agentic\n({inner})"
    return name.replace(" ", "\n")


def _annotate_bars(ax, bars, yerrs, fmt: str = "{:.4f}") -> None:
    """Place numeric labels cleanly above each bar + error bar cap to avoid overlap."""
    for bar, err in zip(bars, yerrs):
        top = bar.get_height() + (err if err is not None else 0.0)
        ax.annotate(
            fmt.format(bar.get_height()),
            xy=(bar.get_x() + bar.get_width() / 2.0, top),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="normal",
            color="#333333",
        )


def _style_axis(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#888888")
    ax.spines["bottom"].set_color("#888888")
    ax.set_axisbelow(True)
    ax.grid(axis="y", linestyle="--", linewidth=0.8, alpha=0.45, color="#BBBBBB")
    ax.tick_params(axis="both", labelsize=11.5, colors="#222222", length=4)


def main():
    parser = argparse.ArgumentParser(description="Generate benchmark comparison SVG figure.")
    parser.add_argument("--results-dir", type=Path, default=BENCHMARK_ROOT / "results")
    args = parser.parse_args()

    summary_path = args.results_dir / "summary.json"
    with open(summary_path, "r") as f:
        summary = json.load(f)

    conds = summary.get("conditions", {})
    names = list(conds.keys())
    labels = [_short_label(n) for n in names]

    # Soft pastel palette with subtle darker borders
    pastel_fills = ["#CFD4DA", "#A8C8EA", "#F7C59F", "#A9DFBF", "#F5B7B1", "#AED6F1"]
    pastel_edges = ["#8C96A0", "#5F8BBF", "#C88959", "#5FA87C", "#C57A73", "#649CC2"]
    fills = [pastel_fills[i % len(pastel_fills)] for i in range(len(names))]
    edges = [pastel_edges[i % len(pastel_edges)] for i in range(len(names))]

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "stixsans",
        "svg.fonttype": "none",
        "axes.titlesize": 15,
        "axes.titleweight": "bold",
        "axes.labelsize": 13,
        "xtick.labelsize": 11.5,
        "ytick.labelsize": 11.5,
        "legend.fontsize": 11,
    })

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.5), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.25, h_pad=0.30, wspace=0.10, hspace=0.14)

    bar_w = 0.56
    err_kw = {"ecolor": "#444444", "elinewidth": 1.3, "capsize": 5, "capthick": 1.3}

    # Panel A: Naturalness Difference (dNf)
    ax = axes[0, 0]
    dnf_means = [conds[n]["final_dnf_mean"] or 0.0 for n in names]
    dnf_stds = [conds[n]["final_dnf_std"] or 0.0 for n in names]
    bars = ax.bar(
        labels, dnf_means, width=bar_w, yerr=dnf_stds,
        color=fills, edgecolor=edges, linewidth=1.2, error_kw=err_kw,
    )
    _annotate_bars(ax, bars, dnf_stds, "{:.4f}")
    if dnf_means:
        y_min = min(m - s for m, s in zip(dnf_means, dnf_stds))
        y_max = max(m + s for m, s in zip(dnf_means, dnf_stds))
        span = max(y_max - y_min, 0.03)
        ax.set_ylim(max(0.0, y_min - span * 0.35), y_max + span * 0.45)
    ax.set_ylabel("Naturalness Difference $dN_f$ (↓ better)", labelpad=8)
    ax.set_title("A. Image-Quality Optimization ($dN_f$)", pad=12)
    _style_axis(ax)

    # Panel B: Downstream Segmentation — Dice
    ax = axes[0, 1]
    cv_names = [n for n in names if conds[n].get("dice_mean") is not None]
    if cv_names:
        cv_labels = [_short_label(n) for n in cv_names]
        cv_fills = [fills[names.index(n)] for n in cv_names]
        cv_edges = [edges[names.index(n)] for n in cv_names]
        dice_m = [conds[n]["dice_mean"] for n in cv_names]
        dice_s = [conds[n]["dice_std"] or 0.0 for n in cv_names]
        bars = ax.bar(
            cv_labels, dice_m, width=bar_w, yerr=dice_s,
            color=cv_fills, edgecolor=cv_edges, linewidth=1.2, error_kw=err_kw,
        )
        _annotate_bars(ax, bars, dice_s, "{:.4f}")
        y_top = max(m + s for m, s in zip(dice_m, dice_s))
        ax.set_ylim(0.0, min(1.0, y_top * 1.28 + 0.04))
        ax.set_ylabel("Dice Score on Held-Out Real Val (↑ better)", labelpad=8)
    else:
        ax.text(0.5, 0.5, "Run train_segmentation.py\nto populate Dice metrics", ha="center", va="center", fontsize=12)
    ax.set_title("B. Downstream Segmentation — Dice", pad=12)
    _style_axis(ax)

    # Panel C: Downstream Segmentation — IoU
    ax = axes[1, 0]
    if cv_names:
        cv_labels = [_short_label(n) for n in cv_names]
        cv_fills = [fills[names.index(n)] for n in cv_names]
        cv_edges = [edges[names.index(n)] for n in cv_names]
        iou_m = [conds[n]["iou_mean"] for n in cv_names]
        iou_s = [conds[n]["iou_std"] or 0.0 for n in cv_names]
        bars = ax.bar(
            cv_labels, iou_m, width=bar_w, yerr=iou_s,
            color=cv_fills, edgecolor=cv_edges, linewidth=1.2, error_kw=err_kw,
        )
        _annotate_bars(ax, bars, iou_s, "{:.4f}")
        y_top = max(m + s for m, s in zip(iou_m, iou_s))
        ax.set_ylim(0.0, min(1.0, y_top * 1.28 + 0.04))
        ax.set_ylabel("IoU on Held-Out Real Val (↑ better)", labelpad=8)
    else:
        ax.text(0.5, 0.5, "Run train_segmentation.py\nto populate IoU metrics", ha="center", va="center", fontsize=12)
    ax.set_title("C. Downstream Segmentation — IoU", pad=12)
    _style_axis(ax)

    # Panel D: Computational Cost Breakdown
    ax = axes[1, 1]
    render_t = np.array([conds[n].get("render_time_mean_s") or 0.0 for n in names], dtype=float)
    eval_t = np.array([conds[n].get("eval_time_mean_s") or 0.0 for n in names], dtype=float)
    other_t = np.array([
        max(0.0, (conds[n].get("runtime_mean_s") or 0.0) - r - e)
        for n, r, e in zip(names, render_t, eval_t)
    ], dtype=float)
    totals = render_t + eval_t + other_t

    ax.bar(labels, render_t, width=bar_w, label="Blender Render", color="#A8C8EA", edgecolor="#5F8BBF", linewidth=1.1)
    ax.bar(labels, eval_t, width=bar_w, bottom=render_t, label="GraNatPy Eval", color="#F7C59F", edgecolor="#C88959", linewidth=1.1)
    ax.bar(labels, other_t, width=bar_w, bottom=render_t + eval_t, label="Agent / LLM", color="#A9DFBF", edgecolor="#5FA87C", linewidth=1.1)

    for idx, tot in enumerate(totals):
        ax.annotate(
            f"{tot:.1f}s",
            xy=(idx, tot),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="normal",
            color="#333333",
        )

    if len(totals):
        ax.set_ylim(0.0, float(np.max(totals)) * 1.32 + 5.0)
    ax.set_ylabel("Mean Runtime per Run (s)", labelpad=8)
    ax.set_title("D. Computational Cost Breakdown", pad=12)
    ax.legend(
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
        columnspacing=1.2,
        handlelength=1.4,
    )
    _style_axis(ax)

    out_fig = args.results_dir / "benchmark_figure.svg"
    fig.savefig(out_fig, format="svg")
    print(f"[Analyse] Saved SVG figure to {out_fig}")


if __name__ == "__main__":
    main()
