"""Çoklu LLM sağlayıcı desteği."""

from __future__ import annotations

from .base import ChatSession, Event, MissingCredentialsError, Notice, Text, ToolCall, ToolResult
from .presets import PRESETS, default_provider, resolve


def create_session(
    provider: str,
    model: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    client=None,
    fallback_model: str | None = None,
) -> ChatSession:
    cfg = resolve(provider, model=model, api_key=api_key, base_url=base_url, fallback_model=fallback_model)
    if cfg.preset.backend == "anthropic":
        from .anthropic_backend import AnthropicSession

        return AnthropicSession(cfg, client=client)
    from .openai_backend import OpenAICompatSession

    return OpenAICompatSession(cfg, client=client)


__all__ = [
    "PRESETS", "ChatSession", "Event", "MissingCredentialsError", "Notice", "Text", "ToolCall", "ToolResult",
    "create_session", "default_provider", "resolve",
]
