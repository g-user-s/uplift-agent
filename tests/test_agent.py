"""Agent döngüsünü sahte HTTP yanıtlarıyla test eder (API anahtarı gerekmez)."""

import json

import anthropic
import httpx2 as httpx

from uplift import agent


def _msg(content, stop_reason):
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 10},
    }


def test_run_turn_calls_tool_and_keeps_history(data_file):
    replies = [
        _msg([{"type": "tool_use", "id": "toolu_1", "name": "explain_customer", "input": {"customer_id": 7}}], "tool_use"),
        _msg([{"type": "text", "text": "Müşteri 7 analiz edildi."}], "end_turn"),
    ]
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=replies[len(requests) - 1])

    client = anthropic.Anthropic(api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    history = [{"role": "user", "content": "Müşteri #7?"}]
    agent.run_turn(client, history)

    assert len(requests) == 2
    first = requests[0]
    assert first["model"] == "claude-opus-5-5"
    assert first["thinking"] == {"type": "adaptive"}
    assert first["fallbacks"] == "default"
    assert {t["name"] for t in first["tools"]} >= {"explain_customer", "calculate_roi"}
    # İkinci istek araç sonucunu içermeli
    tool_result = requests[1]["messages"][-1]["content"][0]
    assert tool_result["type"] == "tool_result" and tool_result["tool_use_id"] == "toolu_1"
    assert json.loads(tool_result["content"][0]["text"] if isinstance(tool_result["content"], list) else tool_result["content"])["customer_id"] == 7

    # Geçmiş: user, assistant(tool_use), user(tool_result), assistant(text)
    assert [m["role"] for m in history] == ["user", "assistant", "user", "assistant"]


def test_rollback_removes_failed_turn():
    history = [
        {"role": "user", "content": "ilk"},
        {"role": "assistant", "content": []},
        {"role": "user", "content": "ikinci"},
        {"role": "assistant", "content": []},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "x", "content": "y"}]},
    ]
    agent._rollback(history)
    assert history == [{"role": "user", "content": "ilk"}, {"role": "assistant", "content": []}]
