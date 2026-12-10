"""Multi-run experiment orchestrator for SynthClaw OE Benchmark."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from oe_benchmark.agents.base import BaseAgent
from oe_benchmark.dataset import load_split_paths
from oe_benchmark.logger import TrialLogger
from oe_benchmark.metrics import load_or_compute_reference_metrics
from oe_benchmark.optimizer import OptimizationToolbox
from oe_benchmark.results_table import aggregate_condition_runs, write_results_tables
from oe_benchmark.scene_adapter import OESceneAdapter


def load_experiment_config(config_path: str | Path) -> tuple[dict[str, Any], Path]:
    cfg_path = Path(config_path).resolve()
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)
    # Resolve relative paths against benchmark root (parent of configs/)
    benchmark_root = cfg_path.parent.parent
    return cfg, benchmark_root


def _is_transient_api_error(exc: Exception) -> bool:
    msg = f"{type(exc).__name__}: {exc}".lower()
    return any(
        tok in msg
        for tok in ("503", "unavailable", "high demand", "429", "rate limit", "resource_exhausted", "overloaded", "timeout")
    )


def run_single_repetition(
    rep_index: int,
    agent: BaseAgent,
    agent_label: str,
    adapter: OESceneAdapter,
    real_images: list[Path],
    reference_metrics: dict[str, Any],
    task_prompt: str,
    cfg: dict[str, Any],
    batch_dir: Path,
    max_api_retries: int = 3,
) -> dict[str, Any]:
    """Execute one completely independent optimization run starting from the unmodified scene."""
    run_id = f"{agent_label}_rep_{rep_index:02d}"
    run_dir = batch_dir / run_id
    logger = TrialLogger(run_dir)

    rep_cfg = {
        **cfg,
        "run_seed": int(cfg["experiment"].get("seed", 42)) + rep_index * 1009,
        "rep_index": rep_index,
        "run_id": run_id,
    }

    last_error: str | None = None
    agent_output: dict[str, Any] = {}
    toolbox: OptimizationToolbox | None = None
    wall_time = 0.0

    for attempt in range(max_api_retries + 1):
        attempt_dir = run_dir if attempt == 0 else run_dir / f"retry_{attempt}"
        toolbox = OptimizationToolbox(
            adapter=adapter,
            real_images=real_images,
            reference_metrics=reference_metrics,
            run_dir=attempt_dir,
            rendering_cfg=cfg["rendering"],
            optimization_cfg=cfg["optimization"],
            logger=logger,
        )
        t0 = time.perf_counter()
        try:
            agent_output = agent.optimize(task=task_prompt, tools=toolbox, config=rep_cfg)
            wall_time = time.perf_counter() - t0
            last_error = None
            break
        except Exception as exc:
            wall_time = time.perf_counter() - t0
            last_error = f"{type(exc).__name__}: {exc}"
            logger.log_event("repetition_error", {"attempt": attempt, "error": last_error})
            if _is_transient_api_error(exc) and attempt < max_api_retries:
                backoff = 10 * (2 ** attempt)
                print(
                    f"[OE Benchmark] {run_id} hit transient API error ({type(exc).__name__}); "
                    f"retrying in {backoff}s (attempt {attempt + 1}/{max_api_retries})...",
                    flush=True,
                )
                time.sleep(backoff)
                continue
            print(f"[OE Benchmark] {run_id} failed: {last_error}", flush=True)
            agent_output = {"explanation": f"Failed with error: {last_error}"}
            break

    assert toolbox is not None

    valid_cands = [c for c in toolbox.candidates if c.get("valid")]
    best_res = toolbox.get_best_candidate()
    best_cand = best_res.get("best_candidate") if best_res.get("status") == "success" else None

    initial_cand = toolbox.candidates[0] if toolbox.candidates else None
    initial_dnf = (
        initial_cand["metrics"].get("naturalness_difference")
        if initial_cand and initial_cand.get("valid")
        else None
    )
    initial_dh = (
        initial_cand["metrics"].get("entropy_difference")
        if initial_cand and initial_cand.get("valid")
        else None
    )

    final_dnf = best_cand["metrics"].get("naturalness_difference") if best_cand else None
    final_dh = best_cand["metrics"].get("entropy_difference") if best_cand else None
    dnf_improvement = (
        float(initial_dnf - final_dnf)
        if initial_dnf is not None and final_dnf is not None
        else None
    )

    completed = bool(
        last_error is None
        and toolbox.inspected
        and len(valid_cands) >= 1
        and best_cand is not None
    )

    dnf_str = f"{final_dnf:.4f}" if final_dnf is not None else "N/A"
    print(
        f"[OE Benchmark] {run_id}: completed={completed}, final_dNf={dnf_str}, "
        f"candidates={len(toolbox.candidates)}, time={wall_time:.1f}s",
        flush=True,
    )

    summary = {
        "run_id": run_id,
        "agent": agent_label,
        "rep_index": rep_index,
        "run_seed": rep_cfg["run_seed"],
        "completed": completed,
        "improved_over_initial": bool(dnf_improvement is not None and dnf_improvement > 0.0),
        "candidates_evaluated": len(toolbox.candidates),
        "valid_candidates": len(valid_cands),
        "failed_renders": toolbox.failed_renders,
        "tool_failures": toolbox.tool_failures,
        "images_rendered": toolbox.total_images_rendered,
        "initial_dnf": initial_dnf,
        "final_dnf": final_dnf,
        "dnf_improvement": dnf_improvement,
        "initial_dh": initial_dh,
        "final_dh": final_dh,
        "best_candidate_id": best_cand["candidate_id"] if best_cand else None,
        "best_parameters": best_cand["parameters"] if best_cand else None,
        "wall_time_s": round(wall_time, 4),
        "render_time_s": round(toolbox.total_render_time_s, 4),
        "eval_time_s": round(toolbox.total_eval_time_s, 4),
        "agent_reasoning_time_s": round(max(0.0, wall_time - toolbox.total_render_time_s - toolbox.total_eval_time_s), 4),
        "input_tokens": agent_output.get("input_tokens", 0),
        "output_tokens": agent_output.get("output_tokens", 0),
        "estimated_cost_usd": agent_output.get("estimated_cost_usd", 0.0),
        "explanation": agent_output.get("explanation", ""),
    }
    logger.write_summary(summary)
    return summary


def run_benchmark_experiment(
    config_path: str | Path,
    agent: BaseAgent,
    agent_label: str,
    repetitions_override: int | None = None,
    include_default_baseline: bool = True,
) -> dict[str, Any]:
    """
    Run N independent repetitions of an agent condition, optionally also recording
    the Default (initial parameters) baseline, and update results/summary.{md,csv,json}.
    """
    cfg, root = load_experiment_config(config_path)
    paths_cfg = cfg["paths"]

    blend_file = root / paths_cfg["blend_file"]
    scene_cfg_path = root / paths_cfg["scene_config"]
    bounds_path = root / paths_cfg["parameter_bounds"]
    prompt_path = root / paths_cfg["agent_prompt"]
    data_dir = root / paths_cfg["data_dir"]
    runs_dir = root / paths_cfg["runs_dir"]
    results_dir = root / paths_cfg["results_dir"]

    task_prompt = prompt_path.read_text() if prompt_path.exists() else ""
    adapter = OESceneAdapter(blend_file, bounds_path, scene_cfg_path)

    real_images, _ = load_split_paths(data_dir, "calibration")
    ref_cache = data_dir / "calibration_reference_metrics.json"
    reference_metrics = load_or_compute_reference_metrics(real_images, cache_path=ref_cache)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    batch_dir = runs_dir / f"{agent_label}_{timestamp}"
    batch_dir.mkdir(parents=True, exist_ok=True)

    reps = repetitions_override if repetitions_override is not None else int(cfg["experiment"].get("repetitions", 10))

    run_summaries: list[dict[str, Any]] = []
    for rep_idx in range(reps):
        summary = run_single_repetition(
            rep_index=rep_idx,
            agent=agent,
            agent_label=agent_label,
            adapter=adapter,
            real_images=real_images,
            reference_metrics=reference_metrics,
            task_prompt=task_prompt,
            cfg=cfg,
            batch_dir=batch_dir,
        )
        run_summaries.append(summary)

    aggregates: dict[str, dict[str, Any]] = {}

    # Derive Default baseline from the deterministic initial candidate of run 0
    if include_default_baseline and run_summaries and run_summaries[0].get("initial_dnf") is not None:
        r0 = run_summaries[0]
        default_summary = {
            "run_id": "default_baseline",
            "agent": "default",
            "completed": True,
            "improved_over_initial": False,
            "initial_dnf": r0["initial_dnf"],
            "final_dnf": r0["initial_dnf"],
            "dnf_improvement": 0.0,
            "final_dh": r0["initial_dh"],
            "best_parameters": adapter.default_parameters(),
            "wall_time_s": round(r0["render_time_s"] / max(1, r0["candidates_evaluated"]) + r0["eval_time_s"] / max(1, r0["candidates_evaluated"]), 4),
            "render_time_s": round(r0["render_time_s"] / max(1, r0["candidates_evaluated"]), 4),
            "eval_time_s": round(r0["eval_time_s"] / max(1, r0["candidates_evaluated"]), 4),
            "images_rendered": int(cfg["rendering"].get("probe_images", 4)),
            "estimated_cost_usd": 0.0,
        }
        aggregates["Default"] = aggregate_condition_runs("Default", [default_summary])

    llm_model_name = getattr(agent, "model", None) or cfg.get("agent", {}).get("model", "llm")
    display_name = {
        "random": "Random search",
        "scripted": "Scripted agent",
        "llm": f"Agentic ({llm_model_name})",
    }.get(agent_label, agent_label)

    aggregates[display_name] = aggregate_condition_runs(display_name, run_summaries)

    meta = {
        "engine": cfg["rendering"].get("engine", "EEVEE"),
        "resolution": f"{cfg['rendering'].get('width', 640)}x{cfg['rendering'].get('height', 360)}",
        "probe_images": cfg["rendering"].get("probe_images", 4),
        "max_candidates": cfg["optimization"].get("max_candidates", 4),
        "calibration_images": len(real_images),
        "reference_naturalness": round(float(reference_metrics["naturalness_mean"]), 6),
        "reference_entropy": round(float(reference_metrics["entropy"]), 6),
    }

    table_paths = write_results_tables(results_dir, aggregates, metadata=meta)

    batch_report = {
        "agent": agent_label,
        "batch_dir": str(batch_dir),
        "metadata": meta,
        "aggregate": aggregates[display_name],
        "runs": run_summaries,
        "results_tables": {k: str(v) for k, v in table_paths.items()},
    }
    with open(batch_dir / "batch_report.json", "w") as f:
        json.dump(batch_report, f, indent=2)

    return batch_report
