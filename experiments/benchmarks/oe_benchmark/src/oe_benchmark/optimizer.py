"""Constrained tool interface (inspect_scene, evaluate_candidate, get_best_candidate) for all agents."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from oe_benchmark.logger import TrialLogger
from oe_benchmark.metrics import evaluate_image_distribution
from oe_benchmark.scene_adapter import OESceneAdapter


class OptimizationToolbox:
    """
    Host-side experiment controller exposed to every agent (Random, Scripted, LLM).
    Enforces candidate budgets, parameter bounds, validity checks, and structured logging.
    """

    def __init__(
        self,
        adapter: OESceneAdapter,
        real_images: list[Path],
        reference_metrics: dict[str, Any],
        run_dir: Path,
        rendering_cfg: dict[str, Any],
        optimization_cfg: dict[str, Any],
        logger: TrialLogger,
    ):
        self.adapter = adapter
        self.real_images = real_images
        self.reference_metrics = reference_metrics
        self.run_dir = Path(run_dir)
        self.rendering_cfg = rendering_cfg
        self.optimization_cfg = optimization_cfg
        self.logger = logger

        self.max_candidates: int = int(optimization_cfg.get("max_candidates", 4))
        self.objective_key: str = str(optimization_cfg.get("objective", "naturalness_difference"))
        self.validity_cfg: dict[str, Any] = optimization_cfg.get("validity_checks", {})

        self.inspected: bool = False
        self.candidates: list[dict[str, Any]] = []
        self.failed_renders: int = 0
        self.tool_failures: int = 0
        self.total_render_time_s: float = 0.0
        self.total_eval_time_s: float = 0.0
        self.total_images_rendered: int = 0

    def inspect_scene(self) -> dict[str, Any]:
        """Tool 1: Return allowed procedural parameters, bounds, and default configuration."""
        info = self.adapter.inspect_scene()
        self.inspected = info.get("status") == "success"
        if not self.inspected:
            self.tool_failures += 1
        self.logger.log_event("inspect_scene", {"status": info.get("status")})
        return info

    def evaluate_candidate(
        self,
        parameters: dict[str, float],
        candidate_id: str | None = None,
    ) -> dict[str, Any]:
        """Tool 2: Validate parameters, render fixed-seed probe batch, and compute metrics."""
        if len(self.candidates) >= self.max_candidates:
            self.tool_failures += 1
            err = {
                "status": "error",
                "message": f"Candidate budget exhausted ({self.max_candidates} max candidates).",
                "candidates_used": len(self.candidates),
                "max_candidates": self.max_candidates,
            }
            self.logger.log_event("evaluate_candidate_rejected", err)
            return err

        idx = len(self.candidates)
        cid = candidate_id or f"cand_{idx:02d}"

        try:
            validated_params = self.adapter.validate_parameters(parameters)
        except ValueError as e:
            self.tool_failures += 1
            err = {"status": "error", "candidate_id": cid, "message": str(e)}
            self.logger.log_event("evaluate_candidate_invalid_params", err)
            return err

        cand_dir = self.run_dir / "candidates" / cid
        num_probe = int(self.rendering_cfg.get("probe_images", 4))
        probe_seed = int(self.rendering_cfg.get("probe_seed", 1001))
        resolution = (
            int(self.rendering_cfg.get("width", 640)),
            int(self.rendering_cfg.get("height", 360)),
        )
        engine = str(self.rendering_cfg.get("engine", "EEVEE"))
        samples = int(self.rendering_cfg.get("samples", 16))
        timeout_per_img = int(self.rendering_cfg.get("timeout_per_image", 60))

        render_res = self.adapter.render_probe_dataset(
            parameters=validated_params,
            output_dir=cand_dir,
            num_images=num_probe,
            seed=probe_seed,
            resolution=resolution,
            engine=engine,
            samples=samples,
            timeout_per_image=timeout_per_img,
            candidate_id=cid,
        )
        self.total_render_time_s += render_res.render_time_s
        self.total_images_rendered += len(render_res.image_paths)

        if render_res.status != "success":
            self.failed_renders += 1
            self.tool_failures += 1
            record = {
                "candidate_id": cid,
                "status": "render_error",
                "valid": False,
                "parameters": validated_params,
                "render_time_s": round(render_res.render_time_s, 4),
                "error": render_res.error,
            }
            self.candidates.append(record)
            self.logger.log_event("evaluate_candidate", record)
            return record

        metrics = evaluate_image_distribution(
            real_images=self.real_images,
            synthetic_images=[Path(p) for p in render_res.image_paths],
            synthetic_masks=[Path(p) for p in render_res.mask_paths],
            metrics=["naturalness", "entropy"],
            reference_metrics=self.reference_metrics,
            validity_cfg=self.validity_cfg,
        )
        self.total_eval_time_s += float(metrics.get("eval_time_s", 0.0))

        record = {
            "candidate_id": cid,
            "status": metrics.get("status", "error"),
            "valid": bool(metrics.get("valid", False)),
            "parameters": validated_params,
            "render_time_s": round(render_res.render_time_s, 4),
            "eval_time_s": metrics.get("eval_time_s", 0.0),
            "metrics": {
                k: metrics[k]
                for k in (
                    "naturalness_real",
                    "naturalness_synthetic",
                    "naturalness_difference",
                    "entropy_real",
                    "entropy_synthetic",
                    "entropy_difference",
                    "brightness_real",
                    "brightness_synthetic",
                    "contrast_real",
                    "contrast_synthetic",
                )
                if k in metrics
            },
            "validity": metrics.get("validity", {}),
            "candidates_remaining": self.max_candidates - (idx + 1),
        }
        self.candidates.append(record)
        self.logger.log_event("evaluate_candidate", record)
        return record

    def get_best_candidate(self) -> dict[str, Any]:
        """Tool 3: Return the lowest-objective valid candidate evaluated so far."""
        valid_cands = [
            c for c in self.candidates
            if c.get("valid") and self.objective_key in c.get("metrics", {})
        ]
        if not valid_cands:
            res = {"status": "empty", "message": "No valid candidates evaluated yet."}
        else:
            best = min(valid_cands, key=lambda c: float(c["metrics"][self.objective_key]))
            res = {
                "status": "success",
                "objective": self.objective_key,
                "best_candidate": best,
                "total_evaluated": len(self.candidates),
            }
        self.logger.log_event("get_best_candidate", {"status": res["status"]})
        return res
