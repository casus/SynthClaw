"""Equal-budget random-search baseline agent."""

from __future__ import annotations

import random
from typing import Any

from oe_benchmark.agents.base import BaseAgent
from oe_benchmark.optimizer import OptimizationToolbox


class RandomAgent(BaseAgent):
    """
    Evaluates the initial default configuration as candidate 0, then draws
    (max_candidates - 1) uniform random configurations within allowed bounds.
    """

    def optimize(
        self,
        task: str,
        tools: OptimizationToolbox,
        config: dict[str, Any],
    ) -> dict[str, Any]:
        scene_info = tools.inspect_scene()
        if scene_info.get("status") != "success":
            return {
                "selected_parameters": None,
                "explanation": f"Scene inspection failed: {scene_info.get('message')}",
            }

        params_meta = scene_info["parameters"]
        default_params = dict(scene_info["default_configuration"])
        rng = random.Random(int(config.get("run_seed", 42)))

        # Candidate 0: always evaluate the unmodified default configuration
        tools.evaluate_candidate(default_params, candidate_id="cand_00_default")

        # Remaining budget: uniform random exploration inside parameter bounds
        for idx in range(1, tools.max_candidates):
            sampled = {
                name: round(rng.uniform(float(meta["min"]), float(meta["max"])), 4)
                for name, meta in params_meta.items()
            }
            tools.evaluate_candidate(sampled, candidate_id=f"cand_{idx:02d}_random")

        best = tools.get_best_candidate()
        best_cand = best.get("best_candidate") if best.get("status") == "success" else None
        return {
            "selected_parameters": best_cand["parameters"] if best_cand else None,
            "explanation": (
                f"Random search evaluated {tools.max_candidates} configurations "
                f"(initial + {tools.max_candidates - 1} uniform random samples) "
                f"and selected {best_cand['candidate_id'] if best_cand else 'none'}."
            ),
            "input_tokens": 0,
            "output_tokens": 0,
            "estimated_cost_usd": 0.0,
        }
