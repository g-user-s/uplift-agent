"""OpenAI-uyumlu backend'i sahte HTTP yanıtlarıyla test eder."""

import json

import httpx2 as httpx
import openai
import pytest

from uplift.llm import Text, ToolCall, ToolResult, create_session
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
