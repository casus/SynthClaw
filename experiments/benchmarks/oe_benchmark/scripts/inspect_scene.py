#!/usr/bin/env python3
"""Inspect the ported OE Blender scene and display allowed optimization parameters."""

import argparse
import json
from pathlib import Path
import sys

BENCHMARK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARK_ROOT / "src"))

from oe_benchmark.scene_adapter import OESceneAdapter


def main():
    parser = argparse.ArgumentParser(description="Inspect the OE Benchmark Blender scene.")
    parser.add_argument("--blend", type=Path, default=BENCHMARK_ROOT / "assets" / "oe_logo_demo.blend")
    parser.add_argument("--bounds", type=Path, default=BENCHMARK_ROOT / "configs" / "parameter_bounds.yaml")
    parser.add_argument("--scene-config", type=Path, default=BENCHMARK_ROOT / "configs" / "oe_scene.yaml")
    args = parser.parse_args()

    adapter = OESceneAdapter(args.blend, args.bounds, args.scene_config)
    info = adapter.inspect_scene()
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
