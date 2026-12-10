"""Provider- and harness-independent agent interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from oe_benchmark.optimizer import OptimizationToolbox


class BaseAgent(ABC):
    """All optimization strategies (Random, Scripted, LLM) implement this exact interface."""

    @abstractmethod
    def optimize(
        self,
        task: str,
        tools: OptimizationToolbox,
        config: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Execute one optimization run using only the provided OptimizationToolbox.

        Must return a dict containing at least:
          - selected_parameters: dict[str, float] | None
          - explanation: str
          - input_tokens: int (optional, default 0)
          - output_tokens: int (optional, default 0)
          - estimated_cost_usd: float (optional, default 0.0)
        """
        raise NotImplementedError
