import pytest

from uplift.llm import MissingCredentialsError, default_provider, resolve

KEYS = ["ANTHROPIC_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY", "GEMINI_API_KEY", "LLM_API_KEY",
        "LLM_PROVIDER", "LLM_MODEL", "LLM_BASE_URL"]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in KEYS:
        monkeypatch.delenv(k, raising=False)


def test_env_and_override_order(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "env-key")
    cfg = resolve("deepseek")
    assert (cfg.api_key, cfg.model, cfg.base_url) == ("env-key", "deepseek-chat", "https://api.deepseek.com")
    monkeypatch.setenv("LLM_MODEL", "deepseek-reasoner")
    assert resolve("deepseek").model == "deepseek-reasoner"
    assert resolve("deepseek", model="x", api_key="arg").api_key == "arg"


def test_missing_key_and_bad_input():
    with pytest.raises(MissingCredentialsError):
        resolve("openai")
    with pytest.raises(ValueError):
        resolve("yok")
    with pytest.raises(ValueError):
        resolve("custom", model="m")  # base URL yok
    assert resolve("anthropic").api_key is None  # SDK profilinden okuyabilir


def test_default_provider(monkeypatch):
    assert default_provider() == "anthropic"
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    assert default_provider() == "gemini"
    monkeypatch.setenv("LLM_PROVIDER", "deepseek")
    assert default_provider() == "deepseek"
