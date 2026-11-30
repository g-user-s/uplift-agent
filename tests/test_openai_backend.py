"""OpenAI-uyumlu backend'i sahte HTTP yanıtlarıyla test eder."""

import json

import httpx2 as httpx
import openai
import pytest

from uplift.llm import Notice, Text, ToolCall, ToolResult, create_session
from uplift.llm.openai_backend import openai_tools


def _completion(message, finish_reason):
    return {
        "id": "chatcmpl-1", "object": "chat.completion", "created": 0, "model": "deepseek-flash",
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def _session(replies, requests, provider="deepseek", **kw):
    def handler(request: httpx.Request) -> httpx.Response:
        requests.append({"url": str(request.url), "body": json.loads(request.content)})
        reply = replies[len(requests) - 1]
        return reply if isinstance(reply, httpx.Response) else httpx.Response(200, json=reply)

    from uplift.llm.presets import resolve

    cfg = resolve(provider, api_key="test", **kw)
    client = openai.OpenAI(api_key="test", base_url=cfg.base_url, http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    return create_session(provider, api_key="test", client=client, **kw)


def test_tool_loop_with_deepseek_preset(data_file):
    replies = [
        _completion({
            "role": "assistant", "content": None, "reasoning_content": "düşünce",
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "explain_customer", "arguments": '{"customer_id": 7}'}},
                {"id": "call_2", "type": "function", "function": {"name": "calculate_roi", "arguments": "{bozuk"}},
            ],
        }, "tool_calls"),
        _completion({"role": "assistant", "content": "Müşteri 7 Persuadable."}, "stop"),
    ]
    requests = []
    session = _session(replies, requests)
    events = list(session.send("Müşteri #7?"))

    assert [type(e) for e in events] == [ToolCall, ToolResult, ToolCall, ToolResult, Text]
    assert events[1].ok and not events[3].ok  # bozuk JSON → hata sonucu, döngü devam eder
    assert requests[0]["url"].startswith("https://api.deepseek.com")
    assert requests[0]["body"]["model"] == "deepseek-flash"
    assert requests[0]["body"]["reasoning_effort"] == "high"
    assert requests[0]["body"]["thinking"] == {"type": "enabled"}  # extra_body gövdeye eklenir
    assert {t["function"]["name"] for t in requests[0]["body"]["tools"]} >= {"explain_customer"}

    second = requests[1]["body"]["messages"]
    assert [m["role"] for m in second] == ["system", "user", "assistant", "tool", "tool"]
    assert second[2]["reasoning_content"] == "düşünce"  # sağlayıcıya özel alan korunur
    assert json.loads(second[3]["content"])["customer_id"] == 7
    assert "hata" in json.loads(second[4]["content"])


def test_gemini_and_custom_presets(data_file):
    requests = []
    s = _session([_completion({"role": "assistant", "content": "selam"}, "stop")], requests, provider="gemini")
    assert [e.text for e in s.send("selam")] == ["selam"]
    assert "generativelanguage.googleapis.com" in requests[0]["url"]
    assert requests[0]["body"]["model"] == "gemini-4-hydrogen"
    assert requests[0]["body"]["reasoning_effort"] == "high"

    requests = []
    s = _session([_completion({"role": "assistant", "content": "ok"}, "stop")], requests,
                 provider="custom", model="llama3.1", base_url="http://localhost:11434/v1")
    list(s.send("x"))
    assert requests[0]["url"].startswith("http://localhost:11434/v1")
    assert requests[0]["body"]["model"] == "llama3.1"
    assert "reasoning_effort" not in requests[0]["body"]


def test_rollback_on_api_error(data_file):
    err = httpx.Response(500, json={"error": {"message": "boom"}})
    s = _session([err, err, err], [])
    s.client = s.client.with_options(max_retries=0)
    with pytest.raises(openai.InternalServerError):
        list(s.send("x"))
    assert [m["role"] for m in s.messages] == ["system"]


def test_schemas_are_simplified():
    for t in openai_tools():
        text = json.dumps(t)
        assert "anyOf" not in text and '"title"' not in text


# --- Limit (429) durumunda yedek modele geçiş -------------------------------------

def _rate_limited(retry_after="30"):
    return httpx.Response(429, json={"error": {"message": "quota"}}, headers={"retry-after": retry_after})


def _fallback_session(replies, requests, fallback="gemma-4-31b-it"):
    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        reply = replies[len(requests) - 1]
        return reply if isinstance(reply, httpx.Response) else httpx.Response(200, json=reply)

    client = openai.OpenAI(api_key="test", base_url="https://example.test/v1", max_retries=0,
                           http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    return create_session("gemini", api_key="test", client=client, fallback_model=fallback)


def test_rate_limit_falls_back_with_tools(data_file):
    replies = [
        _rate_limited(),
        _completion({"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "explain_customer", "arguments": '{"customer_id": 7}'}},
        ]}, "tool_calls"),
        _completion({"role": "assistant", "content": "Gemma yanıtı"}, "stop"),
        # Bekleme süresi içinde ikinci tur doğrudan yedekle gider
        _completion({"role": "assistant", "content": "ikinci"}, "stop"),
    ]
    requests = []
    s = _fallback_session(replies, requests, fallback="yedek-model")
    events = list(s.send("Müşteri #7?"))

    assert isinstance(events[0], Notice) and "yedek-model" in events[0].message
    assert [type(e) for e in events[1:]] == [ToolCall, ToolResult, Text]
    assert requests[0]["model"] == "gemini-4-hydrogen" and requests[0]["reasoning_effort"] == "high"
    assert requests[1]["model"] == "yedek-model" and requests[1]["reasoning_effort"] == "high"
    assert "tools" in requests[1]
    # Geçmişte limit hatasından kalan yarım tur yok
    assert [m["role"] for m in s.messages] == ["system", "user", "assistant", "tool", "assistant"]

    events = list(s.send("devam"))
    assert requests[3]["model"] == "yedek-model"
    assert events[-1].text == "ikinci"


def test_gemma_fallback_uses_data_snapshot_in_one_request(data_file):
    replies = [_rate_limited(), _completion({"role": "assistant", "content": "Özetten yanıt"}, "stop")]
    requests = []
    s = _fallback_session(replies, requests)  # gemma-4-31b-it
    events = list(s.send("50.000 TL bütçeyle müşteri #7 için ne yapmalıyım?"))

    assert events[-1].text == "Özetten yanıt"
    assert len(requests) == 2  # 429 + tek Gemma isteği; araç denemesi yok
    last = requests[1]
    assert last["model"] == "gemma-4-31b-it" and "tools" not in last
    assert last["reasoning_effort"] == "high"  # Gemma 4 thinking_level HIGH
    assert [m["role"] for m in last["messages"]] == ["user"]  # sistem rolü yok
    prompt = last["messages"][0]["content"]
    assert "Persuadable" in prompt and '"customer_id": 7' in prompt
    assert "Bütçe 50,000 TL" in prompt  # bütçe sorudan çıkarıldı
    assert [m["role"] for m in s.messages] == ["system", "user", "assistant"]


def test_rate_limit_without_fallback_raises(data_file):
    s = _fallback_session([_rate_limited()], [], fallback="")
    with pytest.raises(openai.RateLimitError):
        list(s.send("x"))
    assert [m["role"] for m in s.messages] == ["system"]


def test_other_fallback_degrades_to_snapshot_when_tools_rejected(data_file):
    bad = httpx.Response(400, json={"error": {"message": "Function calling is not enabled for this model"}})
    replies = [_rate_limited(), bad, _completion({"role": "assistant", "content": "özet"}, "stop")]
    requests = []
    s = _fallback_session(replies, requests, fallback="yedek-model")
    events = list(s.send("Müşteri #7?"))
    assert events[-1].text == "özet"
    assert "tools" in requests[1] and "tools" not in requests[2]
    assert [m["role"] for m in s.messages] == ["system", "user", "assistant"]


def test_overload_503_and_connection_error_fall_back(data_file):
    overloaded = httpx.Response(503, json={"error": {"message": "The model is overloaded."}})
    requests = []
    s = _fallback_session([overloaded, _completion({"role": "assistant", "content": "gemma"}, "stop")], requests)
    events = list(s.send("Müşteri #4821?"))
    assert "503" in events[0].message and events[-1].text == "gemma"
    assert requests[1]["model"] == "gemma-4-31b-it"

    def boom(request):
        raise httpx.ConnectError("bağlantı yok")

    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) == 1:
            boom(request)
        return httpx.Response(200, json=_completion({"role": "assistant", "content": "yedek"}, "stop"))

    client = openai.OpenAI(api_key="t", base_url="https://example.test/v1", max_retries=0,
                           http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    s = create_session("gemini", api_key="t", client=client)
    assert list(s.send("x"))[-1].text == "yedek"


def test_client_error_does_not_fall_back(data_file):
    bad = httpx.Response(400, json={"error": {"message": "bad"}})
    s = _fallback_session([bad], [])
    with pytest.raises(openai.BadRequestError):
        list(s.send("x"))
