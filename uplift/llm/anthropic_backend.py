"""Anthropic (Claude) backend — SDK Tool Runner."""

from __future__ import annotations

import json
from typing import Iterator

import anthropic
from anthropic.types.beta import BetaMessageParam

from ..tools import ALL_TOOLS
from .base import MAX_ITERATIONS, SYSTEM_PROMPT, Event, MissingCredentialsError, Notice, Text, ToolCall, ToolResult
from .presets import ResolvedConfig


class AnthropicSession:
    def __init__(self, cfg: ResolvedConfig, client: anthropic.Anthropic | None = None) -> None:
        self.provider = cfg.preset.key
        self.model = cfg.model
        if client is None:
            # Anahtar verilmezse SDK ortamdan / `ant auth login` profilinden okur.
            client = anthropic.Anthropic(api_key=cfg.api_key) if cfg.api_key else anthropic.Anthropic()
        self.client = client
        self.history: list[BetaMessageParam] = []

    def send(self, user_text: str) -> Iterator[Event]:
        checkpoint = len(self.history)
        self.history.append({"role": "user", "content": user_text})
        try:
            yield from self._run()
        except TypeError as e:
            del self.history[checkpoint:]
            # SDK, hiç kimlik bilgisi yoksa ilk istekte TypeError fırlatır.
            if "authentication method" in str(e):
                raise MissingCredentialsError(
                    "Anthropic kimlik bilgisi yok. ANTHROPIC_API_KEY ayarlayın veya `ant auth login` çalıştırın."
                ) from e
            raise
        except BaseException:
            del self.history[checkpoint:]
            raise

    def _run(self) -> Iterator[Event]:
        runner = self.client.beta.messages.tool_runner(
            model=self.model,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            tools=ALL_TOOLS,
            messages=list(self.history),
            thinking={"type": "adaptive"},
            output_config={"effort": "medium"},
            cache_control={"type": "ephemeral"},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            max_iterations=MAX_ITERATIONS,
        )
        message = None
        for message in runner:
            if message.stop_reason == "refusal":
                raise RefusalError("Model bu isteği yanıtlamayı reddetti.")
            # Tüm içeriği (thinking blokları dahil) olduğu gibi geçmişe ekle.
            self.history.append({"role": "assistant", "content": message.content})
            for block in message.content:
                if block.type == "text" and block.text.strip():
                    yield Text(block.text)
                elif block.type == "tool_use":
                    yield ToolCall(block.name, dict(block.input or {}))
            tool_response = runner.generate_tool_call_response()  # önbellekli; araçlar iki kez çalışmaz
            if tool_response is not None:
                self.history.append(tool_response)
                for res in tool_response["content"]:
                    yield ToolResult(_tool_name(message, res["tool_use_id"]), not res.get("is_error", False), _preview(res))
        if message is not None and message.stop_reason == "max_tokens":
            yield Notice("warning", "Yanıt uzunluk sınırına takıldı.")


class RefusalError(RuntimeError):
    pass


def _tool_name(message, tool_use_id: str) -> str:
    for b in message.content:
        if b.type == "tool_use" and b.id == tool_use_id:
            return b.name
    return "?"


def _preview(res: dict) -> str:
    content = res.get("content")
    if isinstance(content, list):
        content = " ".join(c.get("text", "") for c in content if isinstance(c, dict))
    text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
    return text[:200]
