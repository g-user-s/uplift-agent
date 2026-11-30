"""Sağlayıcı presetleri.

İki backend var: Anthropic (yerel SDK) ve OpenAI-uyumlu (Chat Completions). OpenAI-uyumlu
backend `base_url` değiştirilerek OpenAI, DeepSeek, Gemini (Google'ın OpenAI-uyumlu
endpoint'i), Groq, OpenRouter, Ollama vb. her servisle çalışır.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Preset:
    key: str
    label: str
    backend: str  # "anthropic" | "openai"
    default_model: str
    api_key_env: str
    base_url: str | None = None
    needs_api_key: bool = True


PRESETS: dict[str, Preset] = {
    p.key: p
    for p in [
        Preset("anthropic", "Anthropic (Claude)", "anthropic", "claude-opus-5-5", "ANTHROPIC_API_KEY"),
        Preset("openai", "OpenAI", "openai", "gpt-5", "OPENAI_API_KEY"),
        Preset("deepseek", "DeepSeek", "openai", "deepseek-chat", "DEEPSEEK_API_KEY", "https://api.deepseek.com"),
        Preset(
            "gemini", "Google Gemini", "openai", "gemini-2.5-flash", "GEMINI_API_KEY",
            "https://generativelanguage.googleapis.com/v1beta/openai/",
        ),
        Preset("custom", "Diğer OpenAI-uyumlu API", "openai", "", "LLM_API_KEY", None, needs_api_key=False),
    ]
}


@dataclass(frozen=True)
class ResolvedConfig:
    preset: Preset
    model: str
    api_key: str | None
    base_url: str | None


def resolve(
    provider: str,
    model: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
) -> ResolvedConfig:
    """Argüman > ortam değişkeni > preset varsayılanı sırasıyla ayarları çözer."""
    from .base import MissingCredentialsError

    if provider not in PRESETS:
        raise ValueError(f"Bilinmeyen sağlayıcı: {provider}. Geçerli: {', '.join(PRESETS)}")
    preset = PRESETS[provider]
    model = model or os.getenv("LLM_MODEL") or preset.default_model
    base_url = base_url or (os.getenv("LLM_BASE_URL") if provider == "custom" else None) or preset.base_url
    api_key = api_key or os.getenv(preset.api_key_env)

    if not model:
        raise ValueError("Model adı gerekli (--model veya LLM_MODEL).")
    if provider == "custom" and not base_url:
        raise ValueError("Özel sağlayıcı için base URL gerekli (--base-url veya LLM_BASE_URL).")
    # Anthropic SDK `ant auth login` profilini de okuyabildiği için anahtarı zorunlu tutmuyoruz.
    if preset.needs_api_key and not api_key and preset.backend != "anthropic":
        raise MissingCredentialsError(f"{preset.label} için API anahtarı yok. {preset.api_key_env} ortam değişkenini ayarlayın.")
    return ResolvedConfig(preset, model, api_key, base_url)


def default_provider() -> str:
    """LLM_PROVIDER ayarlıysa onu, değilse anahtarı bulunan ilk preset'i seçer."""
    env = os.getenv("LLM_PROVIDER")
    if env:
        return env
    for p in PRESETS.values():
        if p.needs_api_key and os.getenv(p.api_key_env):
            return p.key
    return "anthropic"
