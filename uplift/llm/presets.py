"""Sağlayıcı presetleri.

İki backend var: Anthropic (yerel SDK) ve OpenAI-uyumlu (Chat Completions). OpenAI-uyumlu
backend `base_url` değiştirilerek OpenAI, DeepSeek, Gemini (Google'ın OpenAI-uyumlu
endpoint'i), Groq, OpenRouter, Ollama vb. her servisle çalışır.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Preset:
    key: str
    label: str
    backend: str  # "anthropic" | "openai"
    default_model: str
    api_key_env: str
    base_url: str | None = None
    needs_api_key: bool = True
    # İsteğe eklenen sağlayıcıya özel parametreler (ör. Gemini düşünme seviyesi)
    request_params: dict = field(default_factory=dict)
    # Ana model istek limitine (HTTP 429) takılırsa kullanılacak yedek model ve parametreleri
    fallback_model: str | None = None
    fallback_request_params: dict = field(default_factory=dict)


PRESETS: dict[str, Preset] = {
    p.key: p
    for p in [
        Preset("anthropic", "Anthropic (Claude)", "anthropic", "claude-opus-5-5", "ANTHROPIC_API_KEY"),
        Preset("openai", "OpenAI", "openai", "gpt-5", "OPENAI_API_KEY"),
        Preset(
            "deepseek", "DeepSeek", "openai", "deepseek-flash", "DEEPSEEK_API_KEY", "https://api.deepseek.com",
            request_params={"reasoning_effort": "high", "extra_body": {"thinking": {"type": "enabled"}}},
        ),
        Preset(
            "gemini", "Google Gemini", "openai", "gemini-4-hydrogen", "GEMINI_API_KEY",
            "https://generativelanguage.googleapis.com/v1beta/openai/",
            # OpenAI-uyumlu endpoint'te reasoning_effort, Gemini'nin thinking_level ayarına karşılık gelir.
            request_params={"reasoning_effort": "high"},
            # Ücretsiz kotada limit dolarsa aynı anahtarla Gemma 4'e geç (AI Studio: thinking_level HIGH).
            fallback_model="gemma-4-31b-it",
            fallback_request_params={"reasoning_effort": "high"},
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
    fallback_model: str | None = None


def resolve(
    provider: str,
    model: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    fallback_model: str | None = None,
) -> ResolvedConfig:
    """Argüman > ortam değişkeni > preset varsayılanı sırasıyla ayarları çözer."""
    from .base import MissingCredentialsError

    if provider not in PRESETS:
        raise ValueError(f"Bilinmeyen sağlayıcı: {provider}. Geçerli: {', '.join(PRESETS)}")
    preset = PRESETS[provider]
    model = model or os.getenv("LLM_MODEL") or preset.default_model
    base_url = base_url or (os.getenv("LLM_BASE_URL") if provider == "custom" else None) or preset.base_url
    api_key = api_key or os.getenv(preset.api_key_env)
    # Yedek model: argüman > LLM_FALLBACK_MODEL > preset. Boş metin ("") yedeği kapatır.
    if fallback_model is None:
        fallback_model = os.getenv("LLM_FALLBACK_MODEL", preset.fallback_model)
    fallback_model = (fallback_model or "").strip() or None

    if not model:
        raise ValueError("Model adı gerekli (--model veya LLM_MODEL).")
    if provider == "custom" and not base_url:
        raise ValueError("Özel sağlayıcı için base URL gerekli (--base-url veya LLM_BASE_URL).")
    # Anthropic SDK `ant auth login` profilini de okuyabildiği için anahtarı zorunlu tutmuyoruz.
    if preset.needs_api_key and not api_key and preset.backend != "anthropic":
        raise MissingCredentialsError(f"{preset.label} için API anahtarı yok. {preset.api_key_env} ortam değişkenini ayarlayın.")
    return ResolvedConfig(preset, model, api_key, base_url, fallback_model)


def default_provider() -> str:
    """LLM_PROVIDER ayarlıysa onu, değilse anahtarı bulunan ilk preset'i seçer."""
    env = os.getenv("LLM_PROVIDER")
    if env:
        return env
    for p in PRESETS.values():
        if p.needs_api_key and os.getenv(p.api_key_env):
            return p.key
    return "anthropic"
