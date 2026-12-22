#!/usr/bin/env python3
"""
Generate a high-resolution horizontal 5-panel SVG gallery of OE realism levels (L1 -> L5),
where >60% of each column is a razor-sharp zoomed-in inset of the OE letters.

Output:
  experiments/realism_metric_validation/results/oe_realism_levels_gallery.svg
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import yaml

import numpy as np
from PIL import Image
from scipy.ndimage import label
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch, Rectangle

from synthclaw import render_procedural_dataset

EXP_ROOT = Path(__file__).resolve().parent
OE_BENCH_ROOT = EXP_ROOT.parent / "benchmarks" / "oe_benchmark"
sys.path.insert(0, str(EXP_ROOT))

from run_realism_validation import REALISM_LEVELS


def find_macro_letter_roi(mask_path: Path, crop_fraction: float = 0.55) -> tuple[int, int, int, int]:
    """
    Find the largest interior OE logo in a high-res binary mask and return a tight
    macro square crop (x0, y0, x1, y1) covering part of the OE letters plus the
    immediately adjacent tabletop surface so bump, roughness, and grain are clearly visible.
    """
    mask = np.array(Image.open(mask_path).convert("L")) > 127
    lbl, n = label(mask)
    h, w = mask.shape
    margin = int(0.03 * min(h, w))

    candidates = []
    for k in range(1, n + 1):
        ys, xs = np.where(lbl == k)
        y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
        if x0 < margin or y0 < margin or x1 > w - margin or y1 > h - margin:
            continue
        candidates.append((len(ys), x0, y0, x1, y1))

    if not candidates:
        raise RuntimeError(f"No interior OE logo found in {mask_path}")

    candidates.sort(key=lambda t: -t[0])
    _, x0, y0, x1, y1 = candidates[0]

    bw = x1 - x0
    bh = y1 - y0
    # Tight macro square crop centered slightly toward the upper-left/center letter strokes
    # so both the letter surface (bump/roughness/color mix) and tabletop micro-grain fill the frame
    side = int(round(max(bw, bh) * crop_fraction))
    cx = x0 + 0.48 * bw
    cy = y0 + 0.45 * bh

    nx0 = int(round(max(0, min(w - side, cx - side / 2.0))))
    ny0 = int(round(max(0, min(h - side, cy - side / 2.0))))
    nx1 = int(round(min(w, nx0 + side)))
    ny1 = int(round(min(h, ny0 + side)))
    return nx0, ny0, nx1, ny1


def main():
    parser = argparse.ArgumentParser(description="Generate horizontal 5-level OE realism gallery SVG.")
    parser.add_argument("--frame-index", type=int, default=3, help="Frame index (0-based) to display.")
    parser.add_argument("--seed", type=int, default=3001, help="Fixed Blender seed.")
    parser.add_argument("--width", type=int, default=3840, help="4K render width for razor-sharp macro zoom.")
    parser.add_argument("--height", type=int, default=2160, help="4K render height for razor-sharp macro zoom.")
    parser.add_argument("--crop-fraction", type=float, default=0.52, help="Macro crop size as fraction of logo bbox.")
    parser.add_argument("--skip-render", action="store_true")
    args = parser.parse_args()

    blend_file = OE_BENCH_ROOT / "assets" / "oe_logo_demo.blend"
    scene_cfg_path = OE_BENCH_ROOT / "configs" / "oe_scene.yaml"
    with open(scene_cfg_path, "r") as f:
        randomizations = yaml.safe_load(f).get("randomizations", [])

    metrics_path = EXP_ROOT / "results" / "metrics.json"
    metrics_by_rank = {}
    if metrics_path.exists():
        with open(metrics_path, "r") as f:
            for item in json.load(f).get("levels", []):
                metrics_by_rank[item["rank"]] = item

    # Order L1 (Very Low) -> L5 (Very High) left to right
    ordered_levels = sorted(REALISM_LEVELS, key=lambda r: r["rank"])
    hd_root = EXP_ROOT / "renders" / f"hd_gallery_{args.width}x{args.height}"
    hd_root.mkdir(parents=True, exist_ok=True)

    num_frames = args.frame_index + 1
    frame_paths: list[Path] = []
    mask_paths: list[Path] = []

    for lvl in ordered_levels:
        slug = f"level_{lvl['rank']}"
        out_dir = hd_root / slug
        target_img = out_dir / f"{args.frame_index}.png"
        target_mask = out_dir / "masks" / f"{args.frame_index}.png"
        if not args.skip_render or not target_img.exists() or not target_mask.exists():
            print(f"[4K Render] {lvl['name']} ({args.width}x{args.height}, {num_frames} frames) -> {out_dir}")
            res = render_procedural_dataset(
                blend_file=str(blend_file),
                output_dir=str(out_dir),
                num_images=num_frames,
                randomizations=randomizations,
                parameters=lvl["parameters"],
                seed=args.seed,
                resolution=(args.width, args.height),
                engine="EEVEE",
                timeout=90 * num_frames,
            )
            if res.get("status") != "success":
                raise RuntimeError(f"4K render failed for {lvl['name']}: {res}")
        frame_paths.append(target_img)
        mask_paths.append(target_mask)

    # Locate tight macro ROI on part of the OE letters (masks are pixel-identical across all 5 levels)
    x0, y0, x1, y1 = find_macro_letter_roi(mask_paths[-1], crop_fraction=args.crop_fraction)
    zoom_pct = ((x1 - x0) * (y1 - y0)) / float(args.width * args.height) * 100.0
    print(f"[Gallery] Macro OE-letter ROI: ({x0}, {y0}) -> ({x1}, {y1}) [{x1 - x0}x{y1 - y0} px, {zoom_pct:.2f}% of frame]")

    # Style: Arial everywhere (except math symbols), pastel accent borders
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "stixsans",
        "svg.fonttype": "none",
    })

    # Pastel accent borders from L1 (coral) -> L5 (mint)
    accent_colors = ["#C57A73", "#C88959", "#8E63A8", "#5F8BBF", "#5FA87C"]
    box_fills = ["#FDF2F1", "#FDF5EE", "#F6F1FA", "#F0F5FB", "#EFF8F2"]

    # Each column: top = full 16:9 render (1.0), bottom = large macro zoom inset (1.95 -> ~66% of image area!)
    # Generous bottom margin for technical rendering parameter cards
    fig = plt.figure(figsize=(19.5, 8.2))
    gs = fig.add_gridspec(
        nrows=2,
        ncols=5,
        height_ratios=[1.0, 1.95],
        hspace=0.11,
        wspace=0.075,
        left=0.015,
        right=0.985,
        top=0.88,
        bottom=0.175,
    )

    for col, (lvl, img_path, accent, box_fill) in enumerate(zip(ordered_levels, frame_paths, accent_colors, box_fills)):
        img = Image.open(img_path).convert("RGB")
        # Downsample full overview gently to 1280x720 for lighter SVG size while keeping macro crop at full 4K native res!
        full_arr = np.asarray(img.resize((1280, 720), Image.Resampling.LANCZOS))
        crop_arr = np.asarray(img.crop((x0, y0, x1, y1)))
        sx = 1280.0 / float(args.width)
        sy = 720.0 / float(args.height)

        ax_top = fig.add_subplot(gs[0, col])
        ax_bot = fig.add_subplot(gs[1, col])

        # Top: full-scene overview with tight ROI rectangle
        ax_top.imshow(full_arr)
        ax_top.set_xticks([])
        ax_top.set_yticks([])
        for spine in ax_top.spines.values():
            spine.set_edgecolor("#CCCCCC")
            spine.set_linewidth(1.0)

        rx0, ry0, rx1, ry1 = x0 * sx, y0 * sy, x1 * sx, y1 * sy
        rect = Rectangle(
            (rx0, ry0),
            rx1 - rx0,
            ry1 - ry0,
            linewidth=2.0,
            edgecolor=accent,
            facecolor="none",
        )
        ax_top.add_patch(rect)

        # Column title + metrics subtitle above top panel
        m = metrics_by_rank.get(lvl["rank"], {})
        title_str = f"Level {lvl['rank']}: {lvl['name'].split(' (')[0]}"
        sub_str = f"$dN_f$ = {m['dnf']:.3f}   |   FID = {m['fid']:.1f}" if m else ""
        ax_top.set_title(
            f"{title_str}\n{sub_str}" if sub_str else title_str,
            fontsize=13,
            fontweight="bold",
            color="#222222",
            pad=10,
            linespacing=1.35,
        )

        # Bottom (~66% of image area): razor-sharp 4K macro zoom inset of part of the OE letters
        ax_bot.imshow(crop_arr)
        ax_bot.set_xticks([])
        ax_bot.set_yticks([])
        for spine in ax_bot.spines.values():
            spine.set_edgecolor(accent)
            spine.set_linewidth(2.4)

        # Technical rendering parameters card cleanly beneath the macro inset
        p = lvl["parameters"]
        param_text = (
            f"Table:  Bright {p['Table_Brightness']:+.3f}  |  Contr {p['Table_Contrast']:+.2f}\n"
            f"            Rough {p['Table_Roughness']:.2f}   |  Grain {p['Table_Grain_Strength']:.3f}\n"
            f"Logo:   Rough {p['Logo_Roughness']:.3f}  |  Bump {p['Logo_Bump_Strength']:.3f}\n"
            f"            ColorMix {p['Logo_Color_Mix']:.3f}"
        )
        ax_bot.text(
            0.5,
            -0.045,
            param_text,
            transform=ax_bot.transAxes,
            ha="center",
            va="top",
            fontsize=9.5,
            color="#222222",
            linespacing=1.38,
            bbox=dict(
                boxstyle="round,pad=0.45",
                facecolor=box_fill,
                edgecolor=accent,
                linewidth=1.1,
            ),
        )

        # Clean dashed callout lines linking ROI bottom corners to zoom panel top corners
        con_left = ConnectionPatch(
            xyA=(rx0, ry1),
            coordsA=ax_top.transData,
            xyB=(0.0, 1.0),
            coordsB=ax_bot.transAxes,
            color=accent,
            linewidth=1.3,
            linestyle="--",
            alpha=0.85,
        )
        con_right = ConnectionPatch(
            xyA=(rx1, ry1),
            coordsA=ax_top.transData,
            xyB=(1.0, 1.0),
            coordsB=ax_bot.transAxes,
            color=accent,
            linewidth=1.3,
            linestyle="--",
            alpha=0.85,
        )
        fig.add_artist(con_left)
        fig.add_artist(con_right)

    out_svg = EXP_ROOT / "results" / "oe_realism_levels_gallery.svg"
    fig.savefig(out_svg, format="svg", dpi=300)
    print(f"[Gallery] Saved 4K macro horizontal gallery SVG to {out_svg}")


if __name__ == "__main__":
    main()
