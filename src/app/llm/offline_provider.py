"""Deterministic, zero-network provider.

Always available, always fast, byte-identical for identical input. This is
what makes the repo runnable in under a minute by someone who has never heard
of an Anthropic API key, and what lets the whole test suite run in CI with no
secrets.
"""

from __future__ import annotations

import time
from typing import Any

from pydantic import BaseModel

from .base import LLMResult, TaskName
from .offline_templates import OFFLINE_RENDERERS


class OfflineProvider:
    name = "offline"
    model_id = "offline-deterministic-v1"

    def is_available(self) -> bool:
        return True

    def run(
        self,
        task: TaskName,
        context: dict[str, Any],
        schema: type[BaseModel],
    ) -> LLMResult:
        started = time.perf_counter()
        renderer = OFFLINE_RENDERERS[task.value]
        parsed = renderer(context)

        if not isinstance(parsed, schema):
            raise TypeError(
                f"offline renderer for {task.value} returned {type(parsed).__name__}, "
                f"expected {schema.__name__}"
            )

        return LLMResult(
            parsed=parsed,
            provider=self.name,
            model=self.model_id,
            latency_ms=int((time.perf_counter() - started) * 1000),
            input_tokens=None,
            output_tokens=None,
            cache_read_tokens=None,
            stop_reason="end_turn",
            request_id=None,
            degraded=False,
            error=None,
        )
