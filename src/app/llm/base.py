"""The provider seam.

One method, structured output only. ``run`` takes a *task discriminator* and a
structured context dict rather than a rendered prompt string, which is what
makes the two implementations genuinely interchangeable: the Anthropic
provider renders the context through ``prompts.py``, the offline provider
feeds the same context to a pure renderer, and both return the same validated
Pydantic model.

The model can never emit free-floating text into the pipeline. Every LLM
output is a schema instance whose fields the rest of the system reads by name.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field


class TaskName(str, Enum):
    ASSESS_NARRATIVE = "assess_narrative"
    DRAFT_MESSAGES = "draft_messages"
    REPAIR_MESSAGES = "repair_messages"


class LLMUnavailable(RuntimeError):
    """The provider could not answer. Callers fall back rather than fail."""


@dataclass(frozen=True)
class LLMResult:
    parsed: BaseModel
    provider: str
    model: str
    latency_ms: int
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_tokens: int | None = None
    stop_reason: str | None = None
    request_id: str | None = None
    degraded: bool = False
    error: str | None = None


@runtime_checkable
class LLMProvider(Protocol):
    name: str
    model_id: str

    def is_available(self) -> bool: ...

    def run(
        self,
        task: TaskName,
        context: dict[str, Any],
        schema: type[BaseModel],
    ) -> LLMResult: ...


# --------------------------------------------------------------------------
# Structured output schemas
#
# These are the *only* shapes the model is allowed to produce. Note what is
# absent: no scores, no compensation amounts, no seat counts. Every number
# that reaches a decision is computed deterministically before the model is
# called, and passed in as a fact for it to describe.
# --------------------------------------------------------------------------


class NarrativeOutput(BaseModel):
    """Ops-facing summary of one booking's situation."""

    situation_summary: str = Field(
        description=(
            "One paragraph an operations controller can read at a glance: who "
            "is affected, what broke, what the constraint is. 2-4 sentences."
        )
    )
    key_risks: list[str] = Field(
        default_factory=list,
        description="Up to three short risk phrases, e.g. 'unaccompanied minor overnight'.",
    )


class DraftedMessage(BaseModel):
    channel: str = Field(description="One of SMS, EMAIL, PUSH.")
    subject: str | None = Field(default=None, description="EMAIL only; null otherwise.")
    body: str = Field(description="The passenger-facing copy.")
    tone: str = Field(
        default="apologetic_direct",
        description="One of apologetic_direct, reassuring, urgent.",
    )
    entitlements_stated: list[str] = Field(
        default_factory=list,
        description="Entitlement keys explicitly mentioned in the body.",
    )


class MessagesOutput(BaseModel):
    messages: list[DraftedMessage] = Field(
        description="One entry per requested channel, in the order requested."
    )


TASK_SCHEMAS: dict[TaskName, type[BaseModel]] = {
    TaskName.ASSESS_NARRATIVE: NarrativeOutput,
    TaskName.DRAFT_MESSAGES: MessagesOutput,
    TaskName.REPAIR_MESSAGES: MessagesOutput,
}
