"""Deterministic scripted heuristic agent for offline feedback-loop verification."""

from __future__ import annotations

from typing import Any

from oe_benchmark.agents.base import BaseAgent
from oe_benchmark.optimizer import OptimizationToolbox


class ScriptedAgent(BaseAgent):
    """
    Metric-guided heuristic baseline (no LLM API required):
    Starts from default parameters and applies structured surface-appearance
    perturbations guided by the sign of (naturalness_synthetic - naturalness_real).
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

        def clamp(name: str, val: float) -> float:
            lo = float(params_meta[name]["min"])
            hi = float(params_meta[name]["max"])
            return round(max(lo, min(hi, val)), 4)

        # Candidate 0: default
        c0 = tools.evaluate_candidate(default_params, candidate_id="cand_00_default")
        m0 = c0.get("metrics", {})
        b_real = float(m0.get("brightness_real", 180.0))
        b_synth = float(m0.get("brightness_synthetic", 160.0))
        b_step = 0.12 if b_synth < b_real else -0.12

        # Structured heuristic proposals across tabletop + logo parameters
        proposals: list[dict[str, float]] = []

        p1 = dict(default_params)
        if "Table_Brightness" in p1:
            p1["Table_Brightness"] = clamp("Table_Brightness", b_step)
        if "Table_Grain_Strength" in p1:
            p1["Table_Grain_Strength"] = clamp("Table_Grain_Strength", 0.08)
        if "Logo_Bump_Strength" in p1:
            p1["Logo_Bump_Strength"] = clamp("Logo_Bump_Strength", 0.10)
        proposals.append(p1)

        p2 = dict(p1)
        if "Table_Grain_Strength" in p2:
            p2["Table_Grain_Strength"] = clamp("Table_Grain_Strength", 0.16)
        if "Table_Contrast" in p2:
            p2["Table_Contrast"] = clamp("Table_Contrast", 0.12)
        if "Logo_Color_Mix" in p2:
            p2["Logo_Color_Mix"] = clamp("Logo_Color_Mix", 0.15)
        proposals.append(p2)

        p3 = dict(p2)
        if "Table_Grain_Strength" in p3:
            p3["Table_Grain_Strength"] = clamp("Table_Grain_Strength", 0.24)
        if "Table_Roughness" in p3:
            p3["Table_Roughness"] = clamp("Table_Roughness", 0.70)
        if "Logo_Roughness" in p3:
            p3["Logo_Roughness"] = clamp("Logo_Roughness", 0.35)
        proposals.append(p3)

        p4 = dict(p3)
        if "Table_Brightness" in p4:
            p4["Table_Brightness"] = clamp("Table_Brightness", b_step * 1.5)
        if "Logo_Bump_Strength" in p4:
            p4["Logo_Bump_Strength"] = clamp("Logo_Bump_Strength", 0.18)
        proposals.append(p4)

        for idx, prop in enumerate(proposals, start=1):
            if len(tools.candidates) >= tools.max_candidates:
                break
            tools.evaluate_candidate(prop, candidate_id=f"cand_{idx:02d}_scripted")

        if len(tools.candidates) < tools.max_candidates:
            best_so_far = tools.get_best_candidate()
            base = (
                dict(best_so_far["best_candidate"]["parameters"])
                if best_so_far.get("status") == "success"
                else dict(default_params)
            )
            if "Table_Grain_Strength" in base:
                base["Table_Grain_Strength"] = clamp("Table_Grain_Strength", base["Table_Grain_Strength"] * 1.15)
            tools.evaluate_candidate(base, candidate_id=f"cand_{len(tools.candidates):02d}_scripted")

        best = tools.get_best_candidate()
        best_cand = best.get("best_candidate") if best.get("status") == "success" else None
        return {
            "selected_parameters": best_cand["parameters"] if best_cand else None,
            "explanation": (
                f"Scripted heuristic agent evaluated {len(tools.candidates)} configurations "
                f"and selected {best_cand['candidate_id'] if best_cand else 'none'}."
            ),
            "input_tokens": 0,
            "output_tokens": 0,
            "estimated_cost_usd": 0.0,
        }
