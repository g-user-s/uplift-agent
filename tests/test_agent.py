"""Anthropic backend'ini sahte HTTP yanıtlarıyla test eder (API anahtarı gerekmez)."""

import json

import anthropic
import httpx2 as httpx
import pytest

from uplift.llm import Text, ToolCall, ToolResult, create_session


def _msg(content, stop_reason):
    return {
        "id": "msg_test", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
        "content": content, "stop_reason": stop_reason, "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 10},
    }


def _client(replies, requests):
    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        reply = replies[len(requests) - 1]
        return reply if isinstance(reply, httpx.Response) else httpx.Response(200, json=reply)

    return anthropic.Anthropic(api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_anthropic_session_calls_tool_and_keeps_history(data_file):
    replies = [
        _msg([{"type": "tool_use", "id": "toolu_1", "name": "explain_customer", "input": {"customer_id": 7}}], "tool_use"),
        _msg([{"type": "text", "text": "Müşteri 7 analiz edildi."}], "end_turn"),
    ]
    requests = []
    session = create_session("anthropic", client=_client(replies, requests))
    events = list(session.send("Müşteri #7?"))

    assert [type(e) for e in events] == [ToolCall, ToolResult, Text]
    assert events[0].args == {"customer_id": 7} and events[1].ok
    first = requests[0]
    assert first["model"] == "claude-opus-5-5"
    assert first["thinking"] == {"type": "adaptive"}
    assert first["fallbacks"] == "default"
    tool_result = requests[1]["messages"][-1]["content"][0]
    assert tool_result["type"] == "tool_result" and tool_result["tool_use_id"] == "toolu_1"
    assert [m["role"] for m in session.history] == ["user", "assistant", "user", "assistant"]


def test_anthropic_session_rolls_back_on_error(data_file):
    error = httpx.Response(400, json={"type": "error", "error": {"type": "invalid_request_error", "message": "x"}})
    session = create_session("anthropic", client=_client([error], []))
    with pytest.raises(anthropic.BadRequestError):
        list(session.send("merhaba"))
    assert session.history == []
