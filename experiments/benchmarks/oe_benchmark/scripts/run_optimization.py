#!/usr/bin/env python3
"""CLI entrypoint to run the OE Benchmark optimization loop (random, scripted, or llm)."""

import argparse
import json
from pathlib import Path
import sys

BENCHMARK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARK_ROOT / "src"))

from oe_benchmark.agents import LLMAgent, RandomAgent, ScriptedAgent
from oe_benchmark.experiment import run_benchmark_experiment


def main():
    parser = argparse.ArgumentParser(description="Run SynthClaw OE Benchmark optimization.")
    parser.add_argument(
        "--config",
        type=Path,
        default=BENCHMARK_ROOT / "configs" / "experiment.yaml",
        help="Path to experiment.yaml",
    )
    parser.add_argument(
        "--agent",
        choices=["random", "scripted", "llm"],
        default="random",
        help="Agent implementation to run.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional PydanticAI model identifier when --agent llm (e.g., google-gla:gemini-2.5-flash).",
    )
    parser.add_argument(
        "--repetitions",
        type=int,
        default=None,
        help="Override number of independent repetitions from experiment.yaml.",
    )
    args = parser.parse_args()

    if args.agent == "random":
        agent = RandomAgent()
    elif args.agent == "scripted":
        agent = ScriptedAgent()
    else:
        agent = LLMAgent(model=args.model)

    report = run_benchmark_experiment(
        config_path=args.config,
        agent=agent,
        agent_label=args.agent,
        repetitions_override=args.repetitions,
    )

    print("\n=== Benchmark Complete ===")
    print(json.dumps(report["aggregate"], indent=2))
    print("\nQuantitative results written to:")
    for fmt, path in report["results_tables"].items():
        print(f"  - [{fmt}] {path}")


if __name__ == "__main__":
    main()
