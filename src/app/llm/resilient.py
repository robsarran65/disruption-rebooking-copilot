"""Per-call degradation: live provider first, deterministic provider always.

Two layers of protection matter, and they are different:

* **Startup selection** (``factory.get_provider``) - with no API key we never
  even construct a live client.
* **Per-call degradation** (this file) - a key is present but the network dies
  mid-demo. The plan still completes, is flagged ``degraded=True``, and the
  audit event records why.

The result is that the demo cannot fail in front of an audience; it can only
get quieter about it, visibly.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from pydantic import BaseModel

from .base import LLMProvider, LLMResult, LLMUnavailable, TaskName


class ResilientProvider:
    """Decorator, not a third implementation."""

    def __init__(self, primary: LLMProvider, fallback: LLMProvider) -> None:
        self._primary = primary
        self._fallback = fallback

    @property
    def name(self) -> str:
        return self._primary.name

    @property
    def model_id(self) -> str:
        return self._primary.model_id

    def is_available(self) -> bool:
        return True  # the fallback always is

    def run(
        self,
        task: TaskName,
        context: dict[str, Any],
        schema: type[BaseModel],
    ) -> LLMResult:
        try:
            return self._primary.run(task, context, schema)
        except LLMUnavailable as exc:
            result = self._fallback.run(task, context, schema)
            return replace(result, degraded=True, error=str(exc))
