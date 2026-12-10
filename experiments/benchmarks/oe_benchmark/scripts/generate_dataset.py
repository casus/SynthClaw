#!/usr/bin/env python3
"""Generate 128-image synthetic training datasets for each representative condition using identical seeds."""

import argparse
import json
from pathlib import Path
import sys

BENCHMARK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARK_ROOT / "src"))

from oe_benchmark.experiment import load_experiment_config
from oe_benchmark.scene_adapter import OESceneAdapter


def main():
    parser = argparse.ArgumentParser(description="Generate final 128-image synthetic datasets for Stage 7.")
    parser.add_argument("--config", type=Path, default=BENCHMARK_ROOT / "configs" / "experiment.yaml")
    parser.add_argument("--summary-json", type=Path, default=BENCHMARK_ROOT / "results" / "summary.json")
    parser.add_argument("--output-root", type=Path, default=BENCHMARK_ROOT / "runs" / "final_datasets")
    parser.add_argument("--num-images", type=int, default=None)
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=None,
        help="Optional subset of condition names from summary.json (defaults to all present).",
    )
    args = parser.parse_args()

    cfg, root = load_experiment_config(args.config)
    adapter = OESceneAdapter(
        blend_file=root / cfg["paths"]["blend_file"],
        parameter_bounds_path=root / cfg["paths"]["parameter_bounds"],
        scene_config_path=root / cfg["paths"]["scene_config"],
    )

    with open(args.summary_json, "r") as f:
        summary = json.load(f)

    conditions = summary.get("conditions", {})
    selected = args.conditions if args.conditions else list(conditions.keys())

    render_cfg = cfg["rendering"]
    num_images = args.num_images if args.num_images is not None else int(render_cfg.get("final_images", 128))
    final_seed = int(render_cfg.get("final_seed", 2001))
    resolution = (int(render_cfg.get("width", 640)), int(render_cfg.get("height", 360)))
    engine = str(render_cfg.get("engine", "EEVEE"))
    samples = int(render_cfg.get("samples", 16))

    manifest = {}
    for cond_name in selected:
        if cond_name not in conditions:
            print(f"[Generate] Skipping unknown condition '{cond_name}'")
            continue
        params = conditions[cond_name].get("median_parameters") or adapter.default_parameters()
        slug = cond_name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace(":", "_").replace("/", "_")
        out_dir = args.output_root / slug
        print(f"[Generate] Rendering {num_images} images for '{cond_name}' -> {out_dir} (seed={final_seed})")
        res = adapter.render_probe_dataset(
            parameters=params,
            output_dir=out_dir,
            num_images=num_images,
            seed=final_seed,
            resolution=resolution,
            engine=engine,
            samples=samples,
            candidate_id=slug,
        )
        if res.status != "success":
            raise RuntimeError(f"Dataset generation failed for '{cond_name}': {res.error}")
        print(f"  -> Done in {res.render_time_s:.2f}s ({len(res.image_paths)} images, {len(res.mask_paths)} masks)")
        manifest[cond_name] = {
            "slug": slug,
            "output_dir": str(out_dir),
            "num_images": len(res.image_paths),
            "seed": final_seed,
            "parameters": res.parameters,
            "render_time_s": round(res.render_time_s, 4),
        }

    args.output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_root / "datasets_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[Generate] Saved dataset manifest to {manifest_path}")


if __name__ == "__main__":
    main()
