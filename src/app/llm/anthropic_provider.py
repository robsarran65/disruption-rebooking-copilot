"""Live provider backed by the Anthropic Messages API.

Four constraints on current Claude models that will hard-fail a request if you
write them from muscle memory, and which this file therefore does not do:

1. ``temperature`` / ``top_p`` / ``top_k`` are removed. A non-default value
   returns 400. Behaviour is steered by prompting instead.
2. ``thinking={"type": "enabled", "budget_tokens": N}`` is removed and returns
   400. Depth is controlled by ``output_config.effort``.
3. Assistant-turn prefill (a trailing ``{"role": "assistant"}`` message) is
   rejected. Structured output via ``messages.parse`` replaces it.
4. Omitting ``thinking`` runs *adaptive* thinking by default, and ``max_tokens``
   caps thinking plus visible text together - so ``max_tokens`` is sized with
   headroom rather than tight around the expected answer.

We deliberately do **not** set ``thinking={"type": "disabled"}`` even on the
cheap drafting tasks. With thinking off, current models can emit a tool call as
plain text (the call silently never runs) and can leak ``<thinking>`` tags into
visible output. Running adaptive thinking at ``effort: "low"`` gets the same
cost saving without either failure mode.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from .base import LLMResult, LLMUnavailable, TaskName
from .prompts import render


@dataclass(frozen=True)
class TaskConfig:
    effort: str
    max_tokens: int


#: Per-task cost/quality tuning. The narrative is a judgement task and gets
#: medium effort; the drafting tasks are shape-following and get low.
TASK_CONFIG: dict[TaskName, TaskConfig] = {
    TaskName.ASSESS_NARRATIVE: TaskConfig(effort="medium", max_tokens=4000),
    TaskName.DRAFT_MESSAGES: TaskConfig(effort="low", max_tokens=8000),
    TaskName.REPAIR_MESSAGES: TaskConfig(effort="low", max_tokens=8000),
}


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, model_id: str) -> None:
        import anthropic  # imported lazily so the package stays optional

        self._anthropic = anthropic
        self._client = anthropic.Anthropic()
        self.model_id = model_id

    def is_available(self) -> bool:
        """Credentials check only - deliberately no network round trip.

        A startup ping would break the promise that a fresh clone serves its
        first request in under a minute.
        """
        return bool(os.environ.get("ANTHROPIC_API_KEY"))

    def run(
        self,
        task: TaskName,
        context: dict[str, Any],
        schema: type[BaseModel],
    ) -> LLMResult:
        anthropic = self._anthropic
        system, user = render(task, context)
        cfg = TASK_CONFIG[task]
        started = time.perf_counter()

        try:
            response = self._client.messages.parse(
                model=self.model_id,
                max_tokens=cfg.max_tokens,
                system=[
                    {
                        "type": "text",
                        "text": system,
                        # Byte-stable across every request for this task, so it
                        # caches. Volatile facts live in the user turn.
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
                output_config={"effort": cfg.effort},
                messages=[{"role": "user", "content": user}],
                output_format=schema,
            )
        except anthropic.NotFoundError as exc:
            raise LLMUnavailable(f"model {self.model_id} not available: {exc}") from exc
        except anthropic.RateLimitError as exc:
            raise LLMUnavailable("rate limited") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMUnavailable("network error reaching the Anthropic API") from exc
        except anthropic.APIStatusError as exc:
            raise LLMUnavailable(f"HTTP {exc.status_code} from the Anthropic API") from exc

        # Safety classifiers can decline with a 200 and an empty body. Check
        # stop_reason before touching parsed output.
        if response.stop_reason == "refusal":
            category = getattr(getattr(response, "stop_details", None), "category", None)
            raise LLMUnavailable(f"request declined by safety classifiers (category={category})")

        parsed = response.parsed_output
        if parsed is None:
            raise LLMUnavailable(
                f"no structured output returned (stop_reason={response.stop_reason})"
            )

        usage = response.usage
        return LLMResult(
            parsed=parsed,
            provider=self.name,
            model=response.model or self.model_id,
            latency_ms=int((time.perf_counter() - started) * 1000),
            input_tokens=getattr(usage, "input_tokens", None),
            output_tokens=getattr(usage, "output_tokens", None),
            cache_read_tokens=getattr(usage, "cache_read_input_tokens", None),
            stop_reason=response.stop_reason,
            request_id=getattr(response, "_request_id", None),
            degraded=False,
            error=None,
        )
