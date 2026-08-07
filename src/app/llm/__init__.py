"""LLM provider seam: one interface, two interchangeable implementations."""

from .base import (
    TASK_SCHEMAS,
    DraftedMessage,
    LLMProvider,
    LLMResult,
    LLMUnavailable,
    MessagesOutput,
    NarrativeOutput,
    TaskName,
)
from .factory import get_provider, provider_mode
from .offline_provider import OfflineProvider
from .resilient import ResilientProvider

__all__ = [
    "TASK_SCHEMAS",
    "DraftedMessage",
    "LLMProvider",
    "LLMResult",
    "LLMUnavailable",
    "MessagesOutput",
    "NarrativeOutput",
    "OfflineProvider",
    "ResilientProvider",
    "TaskName",
    "get_provider",
    "provider_mode",
]
