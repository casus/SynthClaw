"""Tests for ported OE Blender 5.0 scene, masks, determinism, metrics, and agent tools."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
from PIL import Image
import pytest

BENCHMARK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCHMARK_ROOT / "src"))

from oe_benchmark.agents import RandomAgent, ScriptedAgent
from oe_benchmark.dataset import load_split_paths
from oe_benchmark.logger import TrialLogger
from oe_benchmark.mask_export import mask_coverage, verify_masks_invariant
from oe_benchmark.metrics import evaluate_image_distribution, load_or_compute_reference_metrics
from oe_benchmark.optimizer import OptimizationToolbox
from oe_benchmark.scene_adapter import OESceneAdapter


def _make_adapter() -> OESceneAdapter:
    return OESceneAdapter(
        blend_file=BENCHMARK_ROOT / "assets" / "oe_logo_demo.blend",
        parameter_bounds_path=BENCHMARK_ROOT / "configs" / "parameter_bounds.yaml",
        scene_config_path=BENCHMARK_ROOT / "configs" / "oe_scene.yaml",
    )


def test_scene_inspection_and_parameter_validation():
    adapter = _make_adapter()
    info = adapter.inspect_scene()
    assert info["status"] == "success"
    for name in (
        "Table_Brightness",
        "Table_Contrast",
        "Table_Roughness",
        "Table_Grain_Strength",
        "Logo_Roughness",
        "Logo_Bump_Strength",
        "Logo_Color_Mix",
    ):
        assert name in info["parameters"]
        assert info["parameters"][name]["present_in_blend"] is True

    # Out-of-bounds and unknown parameters must raise ValueError
    with pytest.raises(ValueError):
        adapter.validate_parameters({"Logo_Roughness": 5.0})
    with pytest.raises(ValueError):
        adapter.validate_parameters({"NonExistentParam": 0.5})
    with pytest.raises(ValueError):
        adapter.validate_parameters({"Logo_Roughness": True})


def test_deterministic_rendering_and_mask_invariance(tmp_path: Path):
    adapter = _make_adapter()
    default_p = adapter.default_parameters()
    modified_p = {
        "Table_Brightness": 0.15,
        "Table_Contrast": 0.10,
        "Table_Roughness": 0.70,
        "Table_Grain_Strength": 0.18,
        "Logo_Roughness": 0.25,
        "Logo_Bump_Strength": 0.18,
        "Logo_Color_Mix": 0.30,
    }

    r1 = adapter.render_probe_dataset(default_p, tmp_path / "run_a", num_images=2, seed=777, resolution=(320, 180))
    r2 = adapter.render_probe_dataset(default_p, tmp_path / "run_b", num_images=2, seed=777, resolution=(320, 180))
    r3 = adapter.render_probe_dataset(modified_p, tmp_path / "run_c", num_images=2, seed=777, resolution=(320, 180))

    assert r1.status == "success"
    assert r2.status == "success"
    assert r3.status == "success"

    # Identical params + seed -> deterministic renders (within 1-LSB GPU EEVEE tolerance)
    for p1, p2 in zip(r1.image_paths, r2.image_paths):
        a = np.array(Image.open(p1).convert("RGB"), dtype=np.float32)
        b = np.array(Image.open(p2).convert("RGB"), dtype=np.float32)
        mad = float(np.mean(np.abs(a - b)))
        assert mad < 0.5, f"Non-deterministic render: mean abs diff={mad}"

    # Masks must have non-zero foreground coverage and stay pixel-identical across material changes
    for mp in r1.mask_paths:
        cov = mask_coverage(mp)
        assert 0.005 < cov < 0.50

    invariant, max_diff = verify_masks_invariant(r1.mask_paths, r3.mask_paths)
    assert invariant, f"Masks changed when material parameters changed (max_diff={max_diff})"


def test_metrics_and_agent_toolbox_constraints(tmp_path: Path):
    cal_manifest = BENCHMARK_ROOT / "data" / "calibration_manifest.json"
    if not cal_manifest.exists():
        pytest.skip("Calibration split not prepared yet.")

    adapter = _make_adapter()
    real_images, _ = load_split_paths(BENCHMARK_ROOT / "data", "calibration")
    ref_metrics = load_or_compute_reference_metrics(
        real_images, cache_path=BENCHMARK_ROOT / "data" / "calibration_reference_metrics.json"
    )

    toolbox = OptimizationToolbox(
        adapter=adapter,
        real_images=real_images,
        reference_metrics=ref_metrics,
        run_dir=tmp_path / "toolbox_test",
        rendering_cfg={"engine": "EEVEE", "width": 320, "height": 180, "probe_images": 2, "probe_seed": 1001},
        optimization_cfg={"max_candidates": 2, "objective": "naturalness_difference"},
        logger=TrialLogger(tmp_path / "toolbox_test"),
    )

    # ScriptedAgent obeys max_candidates=2 budget
    agent = ScriptedAgent()
    out = agent.optimize(task="test", tools=toolbox, config={"run_seed": 123})
    assert toolbox.inspected is True
    assert len(toolbox.candidates) == 2
    assert out["selected_parameters"] is not None

    # Exceeding candidate budget must be rejected cleanly
    overflow = toolbox.evaluate_candidate(adapter.default_parameters())
    assert overflow["status"] == "error"
    assert "budget exhausted" in overflow["message"].lower()

    # Invalid parameter rejection
    bad = toolbox.evaluate_candidate({"Logo_Roughness": 99.0})
    assert bad["status"] == "error"


def test_pydantic_ai_llm_agent_with_function_model(tmp_path: Path):
    """Verify LLMAgent completes the full 3-tool PydanticAI loop offline using FunctionModel."""
    pydantic_ai = pytest.importorskip("pydantic_ai")
    from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
    from pydantic_ai.models.function import AgentInfo, FunctionModel

    cal_manifest = BENCHMARK_ROOT / "data" / "calibration_manifest.json"
    if not cal_manifest.exists():
        pytest.skip("Calibration split not prepared yet.")

    from oe_benchmark.agents import LLMAgent

    adapter = _make_adapter()
    real_images, _ = load_split_paths(BENCHMARK_ROOT / "data", "calibration")
    ref_metrics = load_or_compute_reference_metrics(
        real_images, cache_path=BENCHMARK_ROOT / "data" / "calibration_reference_metrics.json"
    )

    toolbox = OptimizationToolbox(
        adapter=adapter,
        real_images=real_images,
        reference_metrics=ref_metrics,
        run_dir=tmp_path / "pai_test",
        rendering_cfg={"engine": "EEVEE", "width": 320, "height": 180, "probe_images": 1, "probe_seed": 1001},
        optimization_cfg={"max_candidates": 2, "objective": "naturalness_difference"},
        logger=TrialLogger(tmp_path / "pai_test"),
    )

    step = {"n": 0}

    def scripted_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        step["n"] += 1
        if step["n"] == 1:
            return ModelResponse(parts=[ToolCallPart("inspect_scene", {})])
        if step["n"] == 2:
            return ModelResponse(
                parts=[ToolCallPart("evaluate_candidate", {"parameters": adapter.default_parameters(), "candidate_id": "c0"})]
            )
        if step["n"] == 3:
            return ModelResponse(
                parts=[ToolCallPart("evaluate_candidate", {
                    "parameters": {
                        "Table_Brightness": 0.10,
                        "Table_Grain_Strength": 0.12,
                        "Logo_Roughness": 0.25,
                        "Logo_Bump_Strength": 0.15,
                        "Logo_Color_Mix": 0.30,
                    },
                    "candidate_id": "c1",
                })]
            )
        if step["n"] == 4:
            return ModelResponse(parts=[ToolCallPart("get_best_candidate", {})])
        return ModelResponse(parts=[TextPart("Optimization finished via 3-tool PydanticAI loop.")])

    agent = LLMAgent(model=FunctionModel(scripted_model))
    out = agent.optimize(
        task="Optimize OE rendering parameters.",
        tools=toolbox,
        config={"agent": {"max_tool_calls": 8, "temperature": 0.0}},
    )
    assert toolbox.inspected is True
    assert len(toolbox.candidates) == 2
    assert out["selected_parameters"] is not None
    assert "PydanticAI" in out["explanation"]

