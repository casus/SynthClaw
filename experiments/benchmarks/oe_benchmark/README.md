# SynthClaw OE Benchmark (`synthclaw-oe-benchmark`)

Reproducible benchmark evaluating whether an LLM-based agent using SynthClaw can iteratively optimize procedural Blender rendering parameters on the [OE Dataset](https://huggingface.co/datasets/ABC-iRobotics/oe_dataset) using quantitative image-quality feedback ($dN_f$, $dH$, optional KID) and improve downstream binary foreground segmentation (Dice, IoU).

## Structure

- `configs/` — YAML experiment config, scene randomization rules, parameter bounds, and fixed agent prompt
- `assets/` — Ported Blender 5.0+ OE scene (`oe_logo_demo.blend`) and `scene_metadata.json`
- `data/` — Versioned calibration/validation split manifests (downloaded images are gitignored)
- `src/oe_benchmark/` — Dataset prep, scene adapter, metric evaluator, experiment runner, and agent abstractions
- `scripts/` — CLI entrypoints (`prepare_dataset.py`, `inspect_scene.py`, `run_optimization.py`, etc.)
- `results/` — Quantitative benchmark result tables (`summary.md`, `summary.csv`, `summary.json`)
- `tests/` — Automated unit and reproducibility tests

## Quickstart (Milestone 1 — No LLM API Required)

```bash
cd experiments/benchmarks/oe_benchmark
python scripts/prepare_dataset.py --calibration-count 64 --validation-count 128
python scripts/run_optimization.py --config configs/experiment.yaml --agent random
```
