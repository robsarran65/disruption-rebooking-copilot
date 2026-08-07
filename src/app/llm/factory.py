"""Provider selection.

Order of precedence:

1. Caller or environment forces offline -> ``OfflineProvider``.
2. Credentials present and the SDK imports -> live, wrapped in a fallback.
3. Otherwise -> ``OfflineProvider``.
"""

from __future__ import annotations

from ..config import Settings, get_settings
from .base import LLMProvider
from .offline_provider import OfflineProvider
from .resilient import ResilientProvider


def get_provider(
    settings: Settings | None = None,
    *,
    force_offline: bool = False,
) -> LLMProvider:
    settings = settings or get_settings()
    offline = OfflineProvider()

    if force_offline or settings.force_offline or not settings.has_anthropic_credentials:
        return offline

    try:
        from .anthropic_provider import AnthropicProvider

        live = AnthropicProvider(settings.anthropic_model)
    except Exception:  # noqa: BLE001 - any construction failure means offline
        return offline

    return ResilientProvider(live, offline)


def provider_mode(provider: LLMProvider) -> str:
    """``"anthropic"`` or ``"offline"`` - what the UI badge reports."""
    return "offline" if provider.name == "offline" else "anthropic"
