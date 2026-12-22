#!/usr/bin/env python3
"""
Granular 5-level realism metric validation on the OE Dataset.

Addresses reviewer comment:
  "The authors select realism metrics based on three manually defined realism levels.
   Is this sufficient to justify the metric selection?"

Renders 5 physically ordered realism levels (Very High -> Very Low) on the ported
OE Blender scene via SynthClaw, computes MSE, NRMSE, SSIM, PSNR, LPIPS, dNf, and FID
against the 43 in-domain real OE photographs, evaluates Spearman rank correlation
with realism rank, and outputs:
  - results/metrics.json & metrics.csv
  - results/extended_table.tex (Custom Dataset 3 levels + OE Benchmark 5 levels)
  - results/realism_monotonicity.svg (Arial pastel vector figure)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import yaml

import numpy as np
from PIL import Image
from scipy import linalg
from scipy.stats import spearmanr
from skimage.metrics import mean_squared_error, peak_signal_noise_ratio, structural_similarity
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF

from synthclaw import render_procedural_dataset

EXP_ROOT = Path(__file__).resolve().parent
OE_BENCH_ROOT = EXP_ROOT.parent / "benchmarks" / "oe_benchmark"

# 5 granular, physically ordered realism levels on oe_logo_demo.blend (all within valid brightness)
# L5 = Agent-calibrated photorealistic -> L4/L3 = intermediate calibration -> L2 = Default OE -> L1 = Flat/glossy CGI
REALISM_LEVELS: list[dict] = [
    {
        "name": "Very High (L5)",
        "short": "L5\n(Very High)",
        "rank": 5,
        "description": "Agent-calibrated tabletop & logo appearance (median LLM config)",
        "parameters": {
            "Table_Brightness": 0.08,
            "Table_Contrast": 0.15,
            "Table_Roughness": 0.40,
            "Table_Grain_Strength": 0.08,
            "Logo_Roughness": 0.42,
            "Logo_Bump_Strength": 0.08,
            "Logo_Color_Mix": 0.15,
        },
    },
    {
        "name": "High (L4)",
        "short": "L4\n(High)",
        "rank": 4,
        "description": "67% interpolation from default toward agent-calibrated appearance",
        "parameters": {
            "Table_Brightness": 0.053,
            "Table_Contrast": 0.10,
            "Table_Roughness": 0.43,
            "Table_Grain_Strength": 0.053,
            "Logo_Roughness": 0.46,
            "Logo_Bump_Strength": 0.053,
            "Logo_Color_Mix": 0.114,
        },
    },
    {
        "name": "Medium (L3)",
        "short": "L3\n(Medium)",
        "rank": 3,
        "description": "33% interpolation from default toward agent-calibrated appearance",
        "parameters": {
            "Table_Brightness": 0.027,
            "Table_Contrast": 0.05,
            "Table_Roughness": 0.47,
            "Table_Grain_Strength": 0.027,
            "Logo_Roughness": 0.50,
            "Logo_Bump_Strength": 0.027,
            "Logo_Color_Mix": 0.078,
        },
    },
    {
        "name": "Low (L2)",
        "short": "L2\n(Low)",
        "rank": 2,
        "description": "Original uncalibrated oe_logo_demo.blend default parameters",
        "parameters": {
            "Table_Brightness": 0.0,
            "Table_Contrast": 0.0,
            "Table_Roughness": 0.50,
            "Table_Grain_Strength": 0.0,
            "Logo_Roughness": 0.545,
            "Logo_Bump_Strength": 0.0,
            "Logo_Color_Mix": 0.042,
        },
    },
    {
        "name": "Very Low (L1)",
        "short": "L1\n(Very Low)",
        "rank": 1,
        "description": "Smooth, glossy, untextured plastic CGI appearance",
        "parameters": {
            "Table_Brightness": -0.06,
            "Table_Contrast": -0.15,
            "Table_Roughness": 0.12,
            "Table_Grain_Strength": 0.0,
            "Logo_Roughness": 0.15,
            "Logo_Bump_Strength": 0.0,
            "Logo_Color_Mix": 0.0,
        },
    },
]


def _load_rgb_resized(path: Path, size: tuple[int, int]) -> np.ndarray:
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        if rgb.size != size:
            rgb = rgb.resize(size, Image.Resampling.BILINEAR)
        return np.asarray(rgb, dtype=np.float32) / 255.0


def _split_into_patches(
    img: Image.Image,
    cols: int = 3,
    rows: int = 2,
    overlap: float = 0.15,
) -> list[Image.Image]:
    """Split an RGB image into a cols x rows grid of patches with fractional overlap."""
    w, h = img.size
    pw = int(round(w / (cols - (cols - 1) * overlap)))
    ph = int(round(h / (rows - (rows - 1) * overlap)))
    sx = (w - pw) / max(1, cols - 1) if cols > 1 else 0.0
    sy = (h - ph) / max(1, rows - 1) if rows > 1 else 0.0

    patches: list[Image.Image] = []
    for r in range(rows):
        y0 = int(round(r * sy))
        y1 = min(h, y0 + ph)
        for c in range(cols):
            x0 = int(round(c * sx))
            x1 = min(w, x0 + pw)
            patches.append(img.crop((x0, y0, x1, y1)))
    return patches


def _extract_inception_features(
    image_paths: list[Path],
    batch_size: int = 32,
    use_patches: bool = True,
    patch_cols: int = 3,
    patch_rows: int = 2,
    patch_overlap: float = 0.15,
) -> np.ndarray:
    from torchvision import models, transforms

    dev = torch.device("mps") if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else torch.device("cpu")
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

    tensors: list[torch.Tensor] = []
    for p in image_paths:
        with Image.open(p) as img:
            rgb = img.convert("RGB")
            if use_patches:
                for patch in _split_into_patches(rgb, cols=patch_cols, rows=patch_rows, overlap=patch_overlap):
                    tensors.append(preprocess(patch))
            else:
                tensors.append(preprocess(rgb))

    feats = []
    with torch.no_grad():
        for start in range(0, len(tensors), batch_size):
            batch = torch.stack(tensors[start : start + batch_size]).to(dev)
            out = model(batch).cpu().numpy()
            feats.append(out)
    return np.concatenate(feats, axis=0)


def compute_fid_from_features(feats_real: np.ndarray, feats_synth: np.ndarray) -> float:
    """Compute Fréchet Inception Distance between two feature matrices."""
    mu1 = np.mean(feats_real, axis=0)
    mu2 = np.mean(feats_synth, axis=0)
    sigma1 = np.cov(feats_real, rowvar=False)
    sigma2 = np.cov(feats_synth, rowvar=False)

    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1 @ sigma2, disp=False)
    if not np.isfinite(covmean).all():
        eps = 1e-6
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset) @ (sigma2 + offset))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fid = float(diff @ diff + np.trace(sigma1 + sigma2 - 2.0 * covmean))
    return max(0.0, fid)


def compute_naturalness_mean(image_paths: list[Path], eval_size: tuple[int, int]) -> float:
    import granatpy

    scores = []
    for p in image_paths:
        with Image.open(p) as img:
            rgb = img.convert("RGB")
            if rgb.size != eval_size:
                rgb = rgb.resize(eval_size, Image.Resampling.BILINEAR)
            arr = np.asarray(rgb, dtype=np.uint8)
        _, nfs, _, _, _ = granatpy.naturalize_rgb_image(arr)
        scores.append(float(np.mean(nfs)))
    return float(np.mean(scores))


def compute_paired_metrics(
    real_paths: list[Path],
    synth_paths: list[Path],
    eval_size: tuple[int, int],
    lpips_fn,
    device: torch.device,
) -> dict[str, float]:
    """Compute MSE, NRMSE, SSIM, PSNR, and LPIPS against deterministic 1-to-1 real OE images."""
    n = min(len(real_paths), len(synth_paths))
    mses, nrmses, ssims, psnrs, lpips_vals = [], [], [], [], []

    for i in range(n):
        r = _load_rgb_resized(real_paths[i], eval_size)
        s = _load_rgb_resized(synth_paths[i], eval_size)

        mse = float(mean_squared_error(r, s))
        rmse = math.sqrt(mse)
        denom = float(np.sqrt(np.mean(r ** 2))) + 1e-8
        nrmse = rmse / denom
        ssim = float(structural_similarity(r, s, data_range=1.0, channel_axis=2))
        psnr = float(peak_signal_noise_ratio(r, s, data_range=1.0))

        r_t = torch.from_numpy(r).permute(2, 0, 1).unsqueeze(0).to(device) * 2.0 - 1.0
        s_t = torch.from_numpy(s).permute(2, 0, 1).unsqueeze(0).to(device) * 2.0 - 1.0
        with torch.no_grad():
            lp = float(lpips_fn(r_t, s_t).item())

        mses.append(mse)
        nrmses.append(nrmse)
        ssims.append(ssim)
        psnrs.append(psnr)
        lpips_vals.append(lp)

    return {
        "mse": float(np.mean(mses)),
        "nrmse": float(np.mean(nrmses)),
        "ssim": float(np.mean(ssims)),
        "psnr": float(np.mean(psnrs)),
        "lpips": float(np.mean(lpips_vals)),
    }


CUSTOM_DATASET_ROWS: list[dict] = [
    {"name": "High", "rank": 3, "mse": 0.0102, "nrmse": 0.1434, "ssim": 0.7808, "psnr": 19.90, "lpips": 0.339, "dnf": 0.046, "fid": 122.80},
    {"name": "Medium", "rank": 2, "mse": 0.0101, "nrmse": 0.1426, "ssim": 0.7973, "psnr": 19.95, "lpips": 0.343, "dnf": 0.266, "fid": 148.53},
    {"name": "Low", "rank": 1, "mse": 0.0295, "nrmse": 0.2435, "ssim": 0.7728, "psnr": 15.30, "lpips": 0.431, "dnf": 0.386, "fid": 166.65},
]


def compute_signed_spearman(rows: list[dict]) -> dict[str, float]:
    ranks = [r["rank"] for r in rows]
    higher_is_better = {"mse": False, "nrmse": False, "ssim": True, "psnr": True, "lpips": False, "dnf": False, "fid": False}
    out: dict[str, float] = {}
    for k, hib in higher_is_better.items():
        vals = [r[k] for r in rows]
        rho, _ = spearmanr(ranks, vals)
        out[k] = float(rho) if hib else float(-rho)
    return out


def write_extended_latex_table(
    rows: list[dict],
    oe_correlations: dict[str, float],
    custom_correlations: dict[str, float],
    out_path: Path,
) -> None:
    """Write the extended LaTeX table combining the original custom dataset + 5-level OE benchmark."""
    best = {
        "mse": min(r["mse"] for r in rows),
        "nrmse": min(r["nrmse"] for r in rows),
        "ssim": max(r["ssim"] for r in rows),
        "psnr": max(r["psnr"] for r in rows),
        "lpips": min(r["lpips"] for r in rows),
        "dnf": min(r["dnf"] for r in rows),
        "fid": min(r["fid"] for r in rows),
    }

    def fmt(val: float, key: str, spec: str, suffix: str = "") -> str:
        s = f"{val:{spec}}{suffix}"
        if abs(val - best[key]) < 1e-9:
            return f"\\textbf{{{s}}}"
        return s

    def fmt_rho_row(label: str, corr: dict[str, float]) -> str:
        def fr(v: float) -> str:
            s = f"{v:+.2f}"
            return f"\\textbf{{{s}}}" if abs(v - 1.0) < 1e-6 else s

        return (
            f"\\multicolumn{{2}}{{l}}{{{label}}} & "
            f"{fr(corr['mse'])} & {fr(corr['nrmse'])} & {fr(corr['ssim'])} & "
            f"{fr(corr['psnr'])} & {fr(corr['lpips'])} & {fr(corr['dnf'])} & {fr(corr['fid'])} \\\\"
        )

    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{llccccccc}",
        r"\hline",
        r"Dataset & Perceived Realism & MSE$\downarrow$ & NRMSE$\downarrow$ & SSIM$\uparrow$ & PSNR$\uparrow$ & LPIPS$\downarrow$ & $dN_f\downarrow$ & FID$\downarrow$ \\ \hline",
        r"\multirow{3}{*}{Custom (3 levels)} & High & 0.0102 & 0.1434 & 0.7808 & 19.90 dB & \textbf{0.339} & \textbf{0.046} & \textbf{122.80} \\",
        r" & Medium & \textbf{0.0101} & \textbf{0.1426} & \textbf{0.7973} & \textbf{19.95 dB} & 0.343 & 0.266 & 148.53 \\",
        r" & Low & 0.0295 & 0.2435 & 0.7728 & 15.30 dB & 0.431 & 0.386 & 166.65 \\",
        fmt_rho_row(r"Custom Spearman $\rho$ ($\uparrow$)", custom_correlations),
        r"\hline",
    ]

    for idx, r in enumerate(rows):
        prefix = f"\\multirow{{{len(rows)}}}{{*}}{{OE Benchmark (5 levels)}}" if idx == 0 else ""
        lines.append(
            f"{prefix} & {r['name']} & "
            f"{fmt(r['mse'], 'mse', '.4f')} & "
            f"{fmt(r['nrmse'], 'nrmse', '.4f')} & "
            f"{fmt(r['ssim'], 'ssim', '.4f')} & "
            f"{fmt(r['psnr'], 'psnr', '.2f', ' dB')} & "
            f"{fmt(r['lpips'], 'lpips', '.3f')} & "
            f"{fmt(r['dnf'], 'dnf', '.3f')} & "
            f"{fmt(r['fid'], 'fid', '.2f')} \\\\"
        )

    lines.append(fmt_rho_row(r"OE Spearman $\rho$ ($\uparrow$)", oe_correlations))
    lines.extend([
        r"\hline",
        r"\end{tabular}",
        r"\caption{Measured and perceived realism across both our custom dataset (3 levels) and the granular 5-level OE Benchmark realism ladder (L5: agent-calibrated to L1: smooth/glossy CGI; $n=32$ renders/level vs. $43$ in-domain real OE photographs; FID computed via $3\times 2$ patches with $15\%$ overlap). Here, MSE is mean square error, NRMSE is normalised root mean square error, SSIM is the structural similarity index measure, PSNR is peak signal-to-noise ratio, LPIPS is learned perceptual image patch similarity, $dN_f$ is the absolute difference between synthetic and real Naturalness, and FID is the Fr\'echet inception distance. Spearman $\rho$ is signed so $+1.00$ indicates perfect monotonic agreement with increasing realism. \textbf{Closest to real} per dataset and \textbf{perfect monotonic correlation}.}",
        r"\label{tab:metrics-realism}",
        r"\end{table}",
    ])
    out_path.write_text("\n".join(lines) + "\n")


def plot_monotonicity_svg(rows: list[dict], correlations: dict[str, float], out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "stixsans",
        "svg.fonttype": "none",
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.labelsize": 12.5,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 10.5,
    })

    # Order L1 (Very Low) -> L5 (Very High) left to right
    ordered = sorted(rows, key=lambda r: r["rank"])
    x_labels = [r["short"] for r in ordered]
    x = np.arange(len(ordered))

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), constrained_layout=True)

    # Panel A: Normalized metric trajectories (0 = worst, 1 = best realism)
    ax = axes[0]
    metric_specs = [
        ("dnf", "$dN_f$ (↓)", False, "#5FA87C", "-o", 2.6),
        ("fid", "FID (↓)", False, "#5F8BBF", "-s", 2.4),
        ("lpips", "LPIPS (↓)", False, "#C88959", "--^", 2.0),
        ("ssim", "SSIM (↑)", True, "#9E7BB5", ":d", 1.8),
        ("mse", "MSE (↓)", False, "#C57A73", ":v", 1.8),
    ]
    for key, label, higher_better, color, style, lw in metric_specs:
        vals = np.array([r[key] for r in ordered], dtype=float)
        vmin, vmax = vals.min(), vals.max()
        span = max(vmax - vmin, 1e-9)
        norm = (vals - vmin) / span if higher_better else (vmax - vals) / span
        ax.plot(x, norm, style, label=label, color=color, linewidth=lw, markersize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_ylim(-0.08, 1.18)
    ax.set_ylabel("Normalized Realism Agreement (0 = lowest, 1 = highest)")
    ax.set_title("A. Metric Response Across 5 Granular OE Realism Levels", pad=10)
    ax.legend(loc="upper left", ncol=3, frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.45, color="#BBBBBB")

    # Panel B: Spearman rank correlation bar chart
    ax = axes[1]
    m_keys = ["mse", "nrmse", "ssim", "psnr", "lpips", "dnf", "fid"]
    m_labels = ["MSE", "NRMSE", "SSIM", "PSNR", "LPIPS", "$dN_f$", "FID"]
    rhos = [correlations[k] for k in m_keys]
    fills = ["#F5B7B1", "#F5B7B1", "#D7BDE2", "#F5B7B1", "#F7C59F", "#A9DFBF", "#A8C8EA"]
    edges = ["#C57A73", "#C57A73", "#8E63A8", "#C57A73", "#C88959", "#5FA87C", "#5F8BBF"]

    bars = ax.bar(m_labels, rhos, width=0.58, color=fills, edgecolor=edges, linewidth=1.2)
    for b, rho in zip(bars, rhos):
        va = "bottom" if rho >= 0 else "top"
        offset = 5 if rho >= 0 else -5
        ax.annotate(
            f"{rho:+.2f}",
            xy=(b.get_x() + b.get_width() / 2.0, rho),
            xytext=(0, offset),
            textcoords="offset points",
            ha="center",
            va=va,
            fontsize=11,
            color="#333333",
        )
    ax.axhline(0.0, color="#666666", linewidth=0.9)
    ax.set_ylim(min(-0.2, min(rhos) - 0.25), 1.22)
    ax.set_ylabel("Signed Spearman Rank Correlation $\\rho$ (↑ better)")
    ax.set_title("B. Monotonicity with Ground-Truth Realism Rank", pad=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", linestyle="--", alpha=0.45, color="#BBBBBB")

    fig.savefig(out_path, format="svg")
    print(f"[Realism Validation] Saved SVG figure to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Run 5-level granular realism metric validation on OE Dataset.")
    parser.add_argument("--num-images", type=int, default=32, help="Images to render per realism level.")
    parser.add_argument("--seed", type=int, default=3001, help="Fixed Blender randomization seed across all levels.")
    parser.add_argument("--skip-render", action="store_true", help="Reuse existing renders in renders/ directory.")
    args = parser.parse_args()

    blend_file = OE_BENCH_ROOT / "assets" / "oe_logo_demo.blend"
    scene_cfg_path = OE_BENCH_ROOT / "configs" / "oe_scene.yaml"
    cal_dir = OE_BENCH_ROOT / "data" / "calibration" / "images"
    cal_ref_path = OE_BENCH_ROOT / "data" / "calibration_reference_metrics.json"

    with open(scene_cfg_path, "r") as f:
        scene_cfg = yaml.safe_load(f)
    randomizations = scene_cfg.get("randomizations", [])

    real_paths = sorted([p for p in cal_dir.iterdir() if p.suffix.lower() == ".png"])
    if not real_paths:
        raise FileNotFoundError(f"No real calibration images found in {cal_dir}")

    eval_size = (640, 360)
    renders_root = EXP_ROOT / "renders"
    results_dir = EXP_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Render all 5 realism levels via SynthClaw using identical seed
    level_image_paths: dict[str, list[Path]] = {}
    for lvl in REALISM_LEVELS:
        slug = f"level_{lvl['rank']}_{lvl['name'].split(' ')[0].lower()}"
        out_dir = renders_root / slug
        if not args.skip_render or not (out_dir / f"{args.num_images - 1}.png").exists():
            print(f"[Render] {lvl['name']} ({args.num_images} images, seed={args.seed}) -> {out_dir}")
            res = render_procedural_dataset(
                blend_file=str(blend_file),
                output_dir=str(out_dir),
                num_images=args.num_images,
                randomizations=randomizations,
                parameters=lvl["parameters"],
                seed=args.seed,
                resolution=eval_size,
                engine="EEVEE",
                timeout=60 * args.num_images,
            )
            if res.get("status") != "success":
                raise RuntimeError(f"Render failed for {lvl['name']}: {res}")
        imgs = [out_dir / f"{i}.png" for i in range(args.num_images)]
        level_image_paths[lvl["name"]] = imgs

    # 2. Precompute real reference Naturalness & InceptionV3 features once
    if cal_ref_path.exists():
        with open(cal_ref_path, "r") as f:
            nf_real = float(json.load(f)["naturalness_mean"])
    else:
        nf_real = compute_naturalness_mean(real_paths, eval_size)
    print(f"[Metrics] Real OE calibration (n={len(real_paths)}): N_r = {nf_real:.4f}")

    feats_real = _extract_inception_features(real_paths)

    import lpips
    dev = torch.device("mps") if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else torch.device("cpu")
    lpips_fn = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()

    # 3. Evaluate all 7 metrics for each realism level
    rows = []
    for lvl in REALISM_LEVELS:
        imgs = level_image_paths[lvl["name"]]
        print(f"[Metrics] Evaluating {lvl['name']} (n={len(imgs)})...")
        paired = compute_paired_metrics(real_paths, imgs, eval_size, lpips_fn, dev)
        nf_synth = compute_naturalness_mean(imgs, eval_size)
        dnf = abs(nf_real - nf_synth)
        feats_synth = _extract_inception_features(imgs)
        fid = compute_fid_from_features(feats_real, feats_synth)

        row = {
            "name": lvl["name"],
            "short": lvl["short"],
            "rank": lvl["rank"],
            "description": lvl["description"],
            "parameters": lvl["parameters"],
            "mse": paired["mse"],
            "nrmse": paired["nrmse"],
            "ssim": paired["ssim"],
            "psnr": paired["psnr"],
            "lpips": paired["lpips"],
            "nf_real": nf_real,
            "nf_synth": nf_synth,
            "dnf": dnf,
            "fid": fid,
        }
        rows.append(row)
        print(
            f"  -> MSE={row['mse']:.4f} NRMSE={row['nrmse']:.4f} SSIM={row['ssim']:.4f} "
            f"PSNR={row['psnr']:.2f}dB LPIPS={row['lpips']:.3f} dNf={row['dnf']:.3f} FID={row['fid']:.2f}"
        )

    # 4. Signed Spearman rank correlation (+1.0 = perfect monotonic agreement with realism rank)
    correlations = compute_signed_spearman(rows)
    custom_correlations = compute_signed_spearman(CUSTOM_DATASET_ROWS)

    # 5. Save JSON, CSV, LaTeX table, and SVG plot
    report = {
        "real_count": len(real_paths),
        "synth_count_per_level": args.num_images,
        "resolution": list(eval_size),
        "seed": args.seed,
        "nf_real": nf_real,
        "levels": rows,
        "signed_spearman_rho": correlations,
        "custom_signed_spearman_rho": custom_correlations,
    }
    with open(results_dir / "metrics.json", "w") as f:
        json.dump(report, f, indent=2)

    fieldnames = ["rank", "name", "mse", "nrmse", "ssim", "psnr", "lpips", "nf_synth", "dnf", "fid"]
    with open(results_dir / "metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    write_extended_latex_table(rows, correlations, custom_correlations, results_dir / "extended_table.tex")
    plot_monotonicity_svg(rows, correlations, results_dir / "realism_monotonicity.svg")

    print("\n=== Signed Spearman Rank Correlations (+1.00 = perfect monotonic agreement) ===")
    for k, rho in correlations.items():
        print(f"  {k.upper():6s}: {rho:+.3f}")
    print(f"\nExtended LaTeX table written to: {results_dir / 'extended_table.tex'}")


if __name__ == "__main__":
    main()
