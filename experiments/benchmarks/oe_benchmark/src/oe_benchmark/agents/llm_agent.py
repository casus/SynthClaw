"""PydanticAI-based LLM agent harness with strictly constrained 3-tool access."""

from __future__ import annotations

import hashlib
from typing import Any

from oe_benchmark.agents.base import BaseAgent
from oe_benchmark.optimizer import OptimizationToolbox


class LLMAgent(BaseAgent):
    """
    Provider-agnostic LLM agent powered by PydanticAI.

    Exposes ONLY three structured tools to the model:
      - inspect_scene()
      - evaluate_candidate(parameters, candidate_id)
      - get_best_candidate()

    The agent never receives shell, filesystem, or direct bpy access.
    Supports any PydanticAI model string (e.g. 'google:gemini-2.5-flash',
    'openai:gpt-4o-mini', 'anthropic:claude-3-5-sonnet-latest') as well as
    PydanticAI's TestModel / FunctionModel for offline testing.
    """

    def __init__(self, model: Any = None):
        self.model = model

    def optimize(
        self,
        task: str,
        tools: OptimizationToolbox,
        config: dict[str, Any],
    ) -> dict[str, Any]:
        try:
            from pydantic_ai import Agent
            from pydantic_ai.usage import UsageLimits
        except ImportError as e:
            raise ImportError(
                "pydantic-ai is required for LLMAgent. Install with: "
                "pip install 'synthclaw-oe-benchmark[llm]' or pip install pydantic-ai"
            ) from e

        agent_cfg = config.get("agent", {})
        model_spec = self.model if self.model is not None else agent_cfg.get("model")
        if not model_spec or model_spec == "none":
            raise ValueError(
                "No LLM model configured. Set agent.model in configs/experiment.yaml "
                "or pass --model <provider:model_id>."
            )

        max_tool_calls = int(agent_cfg.get("max_tool_calls", 12))
        temperature = float(agent_cfg.get("temperature", 0.0))
        prompt_hash = hashlib.sha256(task.encode("utf-8")).hexdigest()[:12]

        tools.logger.log_event(
            "llm_config",
            {
                "model": str(model_spec),
                "temperature": temperature,
                "max_tool_calls": max_tool_calls,
                "prompt_sha256_12": prompt_hash,
            },
        )

        pai_agent: Agent[None, str] = Agent(
            model=model_spec,
            system_prompt=task,
        )

        @pai_agent.tool_plain
        def inspect_scene() -> dict[str, Any]:
            """Inspect the prepared OE Blender scene and return allowed parameter names, bounds, and defaults."""
            return tools.inspect_scene()

        @pai_agent.tool_plain
        def evaluate_candidate(
            parameters: dict[str, float],
            candidate_id: str | None = None,
        ) -> dict[str, Any]:
            """Render a fixed-seed probe batch with the proposed parameter dictionary and return image-quality metrics."""
            return tools.evaluate_candidate(parameters=parameters, candidate_id=candidate_id)

        @pai_agent.tool_plain
        def get_best_candidate() -> dict[str, Any]:
            """Return the best valid rendering configuration found so far."""
            return tools.get_best_candidate()

        user_msg = (
            "Begin the optimization now. First call inspect_scene, then evaluate the initial "
            "default configuration, and iteratively propose improved parameter configurations "
            f"within the budget of {tools.max_candidates} total candidates. Finish by calling "
            "get_best_candidate and summarizing your selected parameters."
        )

        model_settings = {"temperature": temperature} if isinstance(model_spec, str) else None
        result = pai_agent.run_sync(
            user_msg,
            model_settings=model_settings,
            usage_limits=UsageLimits(request_limit=max_tool_calls + 4),
        )

        # pydantic-ai v2 exposes `result.usage` as a property (calling it is deprecated)
        raw_usage = result.usage
        usage = raw_usage() if callable(raw_usage) else raw_usage
        in_tokens = int(getattr(usage, "input_tokens", getattr(usage, "request_tokens", 0)) or 0)
        out_tokens = int(getattr(usage, "output_tokens", getattr(usage, "response_tokens", 0)) or 0)

        # Approximate USD pricing per 1M tokens for common models
        pricing_per_1m = {
            "gpt-4o-mini": (0.15, 0.60),
            "gpt-4o": (2.50, 10.00),
            "gpt-4.1-mini": (0.40, 1.60),
            "gpt-4.1-nano": (0.10, 0.40),
            "gemini-2.5-flash": (0.15, 0.60),
            "gemini-3.5-flash-lite": (0.10, 0.40),
            "gemini-3.5-flash": (0.15, 0.60),
        }
        est_cost = 0.0
        model_str = str(model_spec).lower()
        for key, (in_rate, out_rate) in pricing_per_1m.items():
            if key in model_str:
                est_cost = (in_tokens * in_rate + out_tokens * out_rate) / 1_000_000.0
                break

        best = tools.get_best_candidate()
        best_cand = best.get("best_candidate") if best.get("status") == "success" else None

        return {
            "selected_parameters": best_cand["parameters"] if best_cand else None,
            "explanation": str(result.output),
            "input_tokens": in_tokens,
            "output_tokens": out_tokens,
            "estimated_cost_usd": round(est_cost, 6),
        }
