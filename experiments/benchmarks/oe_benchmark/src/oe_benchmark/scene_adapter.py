"""Independent SynthClaw rendering adapter for the OE Benchmark (no OpenClaw required)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from synthclaw import analyze_blend, render_procedural_dataset


@dataclass
class ParameterSpec:
    name: str
    default: float
    min_value: float
    max_value: float
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "default": self.default,
            "min": self.min_value,
            "max": self.max_value,
            "description": self.description,
        }


@dataclass
class RenderResult:
    candidate_id: str
    status: str
    parameters: dict[str, float]
    seed: int
    engine: str
    resolution: tuple[int, int]
    output_dir: str
    image_paths: list[str] = field(default_factory=list)
    mask_paths: list[str] = field(default_factory=list)
    render_time_s: float = 0.0
    error: str | None = None
    blender_log: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "status": self.status,
            "parameters": self.parameters,
            "seed": self.seed,
            "engine": self.engine,
            "resolution": list(self.resolution),
            "output_dir": self.output_dir,
            "image_paths": self.image_paths,
            "mask_paths": self.mask_paths,
            "render_time_s": round(self.render_time_s, 4),
            "error": self.error,
        }


class OESceneAdapter:
    """
    Wraps SynthClaw's headless Blender API with strict parameter validation,
    deterministic seeding, immutable source scene handling, and mask verification.
    """

    def __init__(
        self,
        blend_file: str | Path,
        parameter_bounds_path: str | Path,
        scene_config_path: str | Path,
    ):
        self.blend_file = Path(blend_file).resolve()
        if not self.blend_file.exists():
            raise FileNotFoundError(f"Blend file not found: {self.blend_file}")

        with open(parameter_bounds_path, "r") as f:
            bounds_cfg = yaml.safe_load(f)
        self.parameter_specs: dict[str, ParameterSpec] = {
            name: ParameterSpec(
                name=name,
                default=float(spec["default"]),
                min_value=float(spec["min"]),
                max_value=float(spec["max"]),
                description=str(spec.get("description", "")),
            )
            for name, spec in bounds_cfg["parameters"].items()
        }

        with open(scene_config_path, "r") as f:
            scene_cfg = yaml.safe_load(f)
        self.randomizations: list[dict[str, Any]] = scene_cfg.get("randomizations", [])
        self.mask_subfolder: str = scene_cfg.get("scene", {}).get("mask_subfolder", "masks")

    def default_parameters(self) -> dict[str, float]:
        return {name: spec.default for name, spec in self.parameter_specs.items()}

    def validate_parameters(self, parameters: dict[str, Any]) -> dict[str, float]:
        """Validate parameter names, numeric types, and allowed min/max bounds."""
        if not isinstance(parameters, dict):
            raise ValueError(f"parameters must be a dict, got {type(parameters).__name__}")

        unknown = set(parameters.keys()) - set(self.parameter_specs.keys())
        if unknown:
            raise ValueError(
                f"Unknown parameter(s): {sorted(unknown)}. "
                f"Allowed: {sorted(self.parameter_specs.keys())}"
            )

        validated = self.default_parameters()
        for name, raw_val in parameters.items():
            if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
                raise ValueError(f"Parameter '{name}' must be numeric, got {type(raw_val).__name__}")
            val = float(raw_val)
            spec = self.parameter_specs[name]
            if not (spec.min_value <= val <= spec.max_value):
                raise ValueError(
                    f"Parameter '{name}'={val} is out of allowed bounds "
                    f"[{spec.min_value}, {spec.max_value}]"
                )
            validated[name] = val
        return validated

    def inspect_scene(self) -> dict[str, Any]:
        """Return allowed parameters, defaults, bounds, and verified Blender Value Nodes."""
        analysis = analyze_blend(str(self.blend_file))
        if analysis.get("status") != "success":
            return {"status": "error", "message": analysis.get("message", "analyze_blend failed")}

        blend_nodes = analysis.get("parameters", {}).get("value_nodes", {})
        exposed = {}
        for name, spec in self.parameter_specs.items():
            node_info = blend_nodes.get(name, {})
            exposed[name] = {
                **spec.to_dict(),
                "current_blend_value": node_info.get("value", spec.default),
                "material": node_info.get("material"),
                "present_in_blend": name in blend_nodes,
            }

        return {
            "status": "success",
            "blend_file": str(self.blend_file),
            "parameters": exposed,
            "default_configuration": self.default_parameters(),
        }

    def render_probe_dataset(
        self,
        parameters: dict[str, Any],
        output_dir: str | Path,
        num_images: int = 4,
        seed: int = 1001,
        resolution: tuple[int, int] = (640, 360),
        engine: str = "EEVEE",
        samples: int = 16,
        timeout_per_image: int = 60,
        candidate_id: str = "candidate",
    ) -> RenderResult:
        """Render a fixed-seed probe or final dataset from the unmodified base .blend file."""
        validated = self.validate_parameters(parameters)
        out_path = Path(output_dir).resolve()
        out_path.mkdir(parents=True, exist_ok=True)

        t0 = time.perf_counter()
        res = render_procedural_dataset(
            blend_file=str(self.blend_file),
            output_dir=str(out_path),
            num_images=num_images,
            randomizations=self.randomizations,
            parameters=validated,
            seed=seed,
            resolution=resolution,
            engine=engine,
            samples=samples,
            timeout=timeout_per_image * max(1, num_images),
        )
        elapsed = time.perf_counter() - t0

        if res.get("status") != "success":
            result = RenderResult(
                candidate_id=candidate_id,
                status="error",
                parameters=validated,
                seed=seed,
                engine=engine,
                resolution=resolution,
                output_dir=str(out_path),
                render_time_s=elapsed,
                error=res.get("message", "Unknown Blender render error"),
                blender_log=res.get("log", ""),
            )
        else:
            image_paths = [str(out_path / f"{i}.png") for i in range(num_images) if (out_path / f"{i}.png").exists()]
            mask_dir = out_path / self.mask_subfolder
            mask_paths = [str(mask_dir / f"{i}.png") for i in range(num_images) if (mask_dir / f"{i}.png").exists()]
            status = "success" if len(image_paths) == num_images and len(mask_paths) == num_images else "error"
            error_msg = None if status == "success" else (
                f"Expected {num_images} images and masks, got {len(image_paths)} images and {len(mask_paths)} masks."
            )
            result = RenderResult(
                candidate_id=candidate_id,
                status=status,
                parameters=validated,
                seed=seed,
                engine=engine,
                resolution=resolution,
                output_dir=str(out_path),
                image_paths=image_paths,
                mask_paths=mask_paths,
                render_time_s=elapsed,
                error=error_msg,
                blender_log=res.get("log", ""),
            )

        # Persist candidate configuration & render metadata as JSON
        with open(out_path / "candidate_config.json", "w") as f:
            json.dump(result.to_dict(), f, indent=2)

        return result
