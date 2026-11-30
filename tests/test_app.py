"""Streamlit arayüzü testleri (streamlit.testing.v1.AppTest)."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import uplift.llm
from uplift.llm import Text, ToolCall, ToolResult

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture
def app():
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    at.sidebar.number_input[0].set_value(3000).run()  # küçük veri → hızlı testler
    return at


def test_dashboard_renders(app):
    app.run()
    assert not app.exception
    labels = [m.label for m in app.metric]
    assert "Ulaşılacak (Persuadable)" in labels and "Maliyet tasarrufu" in labels
    assert len(app.tabs) == 3


def test_threshold_change_updates_segments(app):
    app.run()
    before = next(m.value for m in app.metric if m.label == "Ulaşılacak (Persuadable)")
    app.sidebar.slider[0].set_value(0.30).run()
    after = next(m.value for m in app.metric if m.label == "Ulaşılacak (Persuadable)")
    assert int(after.replace(".", "")) < int(before.replace(".", ""))


class FakeSession:
    provider, model = "fake", "fake-model"

    def send(self, text):
        from uplift.tools import call_tool

        yield ToolCall("explain_customer", {"customer_id": 7})
        result = call_tool("explain_customer", {"customer_id": 7})
        yield ToolResult("explain_customer", True, result[:50])
        yield Text(f"Yanıt: {text}")


def test_chat_uses_selected_provider(app, monkeypatch):
    calls = []

    def fake_create(provider, **kw):
        calls.append((provider, kw))
        return FakeSession()

    monkeypatch.setattr(uplift.llm, "create_session", fake_create)
    app.run()
    app.sidebar.selectbox[0].set_value("deepseek").run()
    app.chat_input[0].set_value("Müşteri #7?").run()
    assert not app.exception
    assert calls and calls[0][0] == "deepseek" and calls[0][1]["model"] == "deepseek-flash"
    assert any("Yanıt: Müşteri #7?" in m.value for m in app.markdown)


def test_chat_shows_missing_key_error(app, monkeypatch):
    for k in ("OPENAI_API_KEY", "LLM_MODEL"):
        monkeypatch.delenv(k, raising=False)
    app.run()
    app.sidebar.selectbox[0].set_value("openai").run()
    app.chat_input[0].set_value("selam").run()
    assert any("API anahtarı yok" in e.value for e in app.error)


def test_secrets_are_copied_to_env(monkeypatch):
    import os

    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    at = AppTest.from_file(APP, default_timeout=120)
    at.secrets["DEEPSEEK_API_KEY"] = "sk-from-secrets"
    try:
        at.run()
        assert os.environ.get("DEEPSEEK_API_KEY") == "sk-from-secrets"
        assert at.sidebar.selectbox[0].value == "deepseek"  # anahtarı olan sağlayıcı seçilir
    finally:
        os.environ.pop("DEEPSEEK_API_KEY", None)  # sonraki testlere sızmasın


def test_server_key_message_limit(app, monkeypatch):
    calls = []
    monkeypatch.setenv("DEMO_MAX_MESSAGES", "1")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sunucu-anahtari")
    monkeypatch.setattr(uplift.llm, "create_session", lambda provider, **kw: calls.append(kw) or FakeSession())
    app.run()
    app.chat_input[0].set_value("bir").run()
    app.chat_input[0].set_value("iki").run()
    assert any("sınırı doldu" in w.value for w in app.warning)
    assert not any("Yanıt: iki" in m.value for m in app.markdown)

    # Kendi anahtarını girince sınır kalkar
    app.sidebar.text_input(key="key_anthropic").set_value("kendi-anahtarim").run()
    app.chat_input[0].set_value("üç").run()
    assert any("Yanıt: üç" in m.value for m in app.markdown)
    assert calls[-1]["api_key"] == "kendi-anahtarim"


def test_gemini_fallback_model_is_passed(app, monkeypatch):
    calls = []
    monkeypatch.setattr(uplift.llm, "create_session", lambda provider, **kw: calls.append(kw) or FakeSession())
    app.run()
    app.sidebar.selectbox[0].set_value("gemini").run()
    assert app.sidebar.text_input(key="fb_gemini").value == "gemma-4-31b-it"
    app.chat_input[0].set_value("selam").run()
    assert calls[-1]["fallback_model"] == "gemma-4-31b-it"
    assert any("limit dolarsa" in c.value for c in app.caption)


def test_failed_request_does_not_use_message_quota(app, monkeypatch):
    import openai

    class Failing:
        provider, model, fallback_model = "fake", "m", None

        def send(self, text):
            import httpx2

            raise openai.APIConnectionError(request=httpx2.Request("POST", "https://example.test"))
            yield  # noqa

    monkeypatch.setenv("DEMO_MAX_MESSAGES", "2")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sunucu")
    monkeypatch.setattr(uplift.llm, "create_session", lambda provider, **kw: Failing())
    app.run()
    app.chat_input[0].set_value("x").run()
    assert any("bağlanılamadı" in e.value for e in app.error)
    assert any("kalan 2/2" in c.value for c in app.caption)
