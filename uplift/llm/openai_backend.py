"""OpenAI-uyumlu backend (Chat Completions + function calling).

OpenAI, DeepSeek, Gemini (OpenAI-uyumlu endpoint), Groq, OpenRouter, Ollama vb. ile çalışır.
"""

from __future__ import annotations

import copy
import json
import time
from typing import Any, Iterator

import openai

from ..tools import call_tool, context_snapshot, tool_schemas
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


FALLBACK_COOLDOWN_S = 60.0  # limit (429) sonrası, sunucu süre bildirmezse
OVERLOAD_COOLDOWN_S = 30.0  # aşırı yük / sunucu hatası (5xx) / bağlantı sorunu sonrası

# Bu hatalarda ana model o an yanıt veremiyor demektir: yedek model varsa ona geçilir.
#   RateLimitError (429): kota/istek limiti
#   InternalServerError (5xx): ör. 503 "model aşırı yüklü"
#   APIConnectionError: bağlantı koptu / zaman aşımı
FALLBACK_ERRORS = (openai.RateLimitError, openai.InternalServerError, openai.APIConnectionError)


def _cooldown(err: Exception) -> float:
    """Ana modelin yeniden deneneceği zamana kadar bekleme (saniye)."""
    if not isinstance(err, openai.RateLimitError):
        return OVERLOAD_COOLDOWN_S
    try:
        value = float(err.response.headers.get("retry-after", ""))
    except (TypeError, ValueError, AttributeError):
        return FALLBACK_COOLDOWN_S
    return min(max(value, 10.0), 3600.0)


def _reason(err: Exception) -> str:
    if isinstance(err, openai.RateLimitError):
        return "istek limitine takıldı (429)"
    if isinstance(err, openai.APIStatusError):
        return f"şu an yanıt veremiyor ({err.status_code})"
    return "bağlantı hatası verdi"


class OpenAICompatSession:
    def __init__(self, cfg: ResolvedConfig, client: openai.OpenAI | None = None) -> None:
        self.provider = cfg.preset.key
        self.model = cfg.model
        self.fallback_model = cfg.fallback_model
        # Yedek model varsa 429/5xx'te SDK'nın bekleyip tekrar denemesi yerine hemen yedeğe geçilir.
        # Yerel servisler (ör. Ollama) anahtar istemeyebilir; SDK yine de bir değer bekler.
        self.client = client or openai.OpenAI(
            api_key=cfg.api_key or "not-needed", base_url=cfg.base_url, max_retries=0 if self.fallback_model else 2
        )
        self.messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.tools = openai_tools()
        self.request_params = dict(cfg.preset.request_params)
        self.fallback_params = dict(cfg.preset.fallback_request_params)
        self._fallback_until = 0.0  # bu zamana kadar doğrudan yedek model kullanılır
        # Gemma modelleri doğrudan veri özetiyle çağrılır: tek istek, ~2K token (ücretsiz kotada 16K token/dk
        # sınırına sığar; araçlı döngü soru başına 4-5 istek ve ~10K token harcar). Diğer yedekler önce
        # araçlarla denenir, reddederlerse veri özetine geçilir.
        self._fallback_uses_tools = not (self.fallback_model or "").lower().startswith("gemma")

    def send(self, user_text: str) -> Iterator[Event]:
        checkpoint = len(self.messages)
        self.messages.append({"role": "user", "content": user_text})
        try:
            yield from self._run(user_text, checkpoint)
        except BaseException:
            del self.messages[checkpoint:]
            raise

    def _run(self, user_text: str, checkpoint: int) -> Iterator[Event]:
        if self.fallback_model and time.monotonic() < self._fallback_until:
            yield Notice("info", f"{self.model} az önce yanıt veremedi; bu yanıt {self.fallback_model} ile üretiliyor.")
            yield from self._run_fallback(user_text, checkpoint)
            return
        try:
            yield from self._tool_loop(self.model, self.request_params)
        except FALLBACK_ERRORS as e:
            if not self.fallback_model:
                raise
            self._fallback_until = time.monotonic() + _cooldown(e)
            del self.messages[checkpoint + 1:]  # yarım kalan turu at, kullanıcı mesajı kalsın
            yield Notice("warning", f"{self.model} {_reason(e)}; bu yanıt {self.fallback_model} ile üretiliyor.")
            yield from self._run_fallback(user_text, checkpoint)

    def _run_fallback(self, user_text: str, checkpoint: int) -> Iterator[Event]:
        if self._fallback_uses_tools:
            try:
                yield from self._tool_loop(self.fallback_model, self.fallback_params)
                return
            except openai.BadRequestError:
                # Yedek model araçları, sistem talimatını ya da geçmişteki alanları kabul etmedi:
                # veri özetini hazırlayıp tek istekle yanıt al.
                del self.messages[checkpoint + 1:]
                self._fallback_uses_tools = False
        yield from self._context_answer(user_text, checkpoint)

    def _context_answer(self, user_text: str, checkpoint: int) -> Iterator[Event]:
        snapshot = context_snapshot(user_text)
        yield ToolCall("context_snapshot", {"soru": user_text})
        yield ToolResult("context_snapshot", True, "veri özeti hazırlandı")
        transcript = []
        for m in self.messages[1:checkpoint]:
            if m["role"] in ("user", "assistant") and isinstance(m.get("content"), str) and m["content"].strip():
                transcript.append(f"{'Kullanıcı' if m['role'] == 'user' else 'Asistan'}: {m['content']}")
        prompt = (
            f"{SYSTEM_PROMPT}\n\n"
            "Bu yanıtta araç çağıramazsın. Aşağıdaki VERİ, araçlardan az önce alınmış güncel sonuçlardır; "
            "yalnızca bu sayıları kullan, eksik bilgi varsa bunu söyle.\n\n"
            f"VERİ:\n{json.dumps(snapshot, ensure_ascii=False, default=float)}\n\n"
            + ("ÖNCEKİ SOHBET:\n" + "\n".join(transcript) + "\n\n" if transcript else "")
            + f"Kullanıcı: {user_text}"
        )
        resp = self.client.chat.completions.create(
            model=self.fallback_model, messages=[{"role": "user", "content": prompt}], **self.fallback_params
        )
        text = resp.choices[0].message.content or ""
        self.messages.append({"role": "assistant", "content": text})
        if text.strip():
            yield Text(text)

    def _tool_loop(self, model: str, params: dict) -> Iterator[Event]:
        for _ in range(MAX_ITERATIONS):
            resp = self.client.chat.completions.create(
                model=model, messages=self.messages, tools=self.tools, **params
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
