"""OpenAI-uyumlu backend (Chat Completions + function calling).

OpenAI, DeepSeek, Gemini (OpenAI-uyumlu endpoint), Groq, OpenRouter, Ollama vb. ile çalışır.
"""

from __future__ import annotations

import copy
import json
from typing import Any, Iterator

import openai

from ..tools import call_tool, tool_schemas
from .base import MAX_ITERATIONS, SYSTEM_PROMPT, Event, Notice, Text, ToolCall, ToolResult, is_error_result
from .presets import ResolvedConfig


def _simplify(schema: Any) -> Any:
    """Bazı uyumlu servislerin desteklemediği yapıları sadeleştirir.

    `anyOf: [{type: X}, {type: null}]` → `{type: X}` (alan zaten `required` dışında), `title` kaldırılır.
    """
    if isinstance(schema, list):
        return [_simplify(s) for s in schema]
    if not isinstance(schema, dict):
        return schema
    s = {k: _simplify(v) for k, v in schema.items() if k != "title"}
    any_of = s.get("anyOf")
    if isinstance(any_of, list):
        non_null = [x for x in any_of if x.get("type") != "null"]
        if len(non_null) == 1:
            s.pop("anyOf")
            s = {**non_null[0], **s}
    if s.get("default", 0) is None:
        s.pop("default")
    return s


def openai_tools() -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": _simplify(copy.deepcopy(t["input_schema"])),
            },
        }
        for t in tool_schemas()
    ]


class OpenAICompatSession:
    def __init__(self, cfg: ResolvedConfig, client: openai.OpenAI | None = None) -> None:
        self.provider = cfg.preset.key
        self.model = cfg.model
        # Yerel servisler (ör. Ollama) anahtar istemeyebilir; SDK yine de bir değer bekler.
        self.client = client or openai.OpenAI(api_key=cfg.api_key or "not-needed", base_url=cfg.base_url)
        self.messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.tools = openai_tools()
        self.request_params = dict(cfg.preset.request_params)

    def send(self, user_text: str) -> Iterator[Event]:
        checkpoint = len(self.messages)
        self.messages.append({"role": "user", "content": user_text})
        try:
            yield from self._run()
        except BaseException:
            del self.messages[checkpoint:]
            raise

    def _run(self) -> Iterator[Event]:
        for _ in range(MAX_ITERATIONS):
            resp = self.client.chat.completions.create(
                model=self.model, messages=self.messages, tools=self.tools, **self.request_params
            )
            choice = resp.choices[0]
            msg = choice.message

            entry: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
            if msg.tool_calls:
                entry["tool_calls"] = [tc.model_dump(exclude_none=True) for tc in msg.tool_calls]
            # Sağlayıcıya özel alanları koru (ör. DeepSeek reasoning_content, Gemini thought signature).
            for k, v in (msg.model_extra or {}).items():
                if v is not None:
                    entry[k] = v
            self.messages.append(entry)

            if msg.content and msg.content.strip():
                yield Text(msg.content)
            if not msg.tool_calls:
                if choice.finish_reason == "length":
                    yield Notice("warning", "Yanıt uzunluk sınırına takıldı.")
                return

            for tc in msg.tool_calls:
                name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                    if not isinstance(args, dict):
                        raise ValueError("argümanlar nesne olmalı")
                except (json.JSONDecodeError, ValueError) as e:
                    args, result = {}, json.dumps({"hata": f"Geçersiz argüman JSON'u: {e}"}, ensure_ascii=False)
                else:
                    result = None
                yield ToolCall(name, args)
                if result is None:
                    result = call_tool(name, args)
                yield ToolResult(name, not is_error_result(result), result[:200])
                self.messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

        yield Notice("warning", f"{MAX_ITERATIONS} araç turu sınırına ulaşıldı; yanıt yarım kalmış olabilir.")
