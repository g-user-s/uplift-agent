"""Uplift Agent — terminal sohbet arayüzü.

Örnekler:
    python agent.py                              # LLM_PROVIDER veya anahtarı bulunan ilk sağlayıcı
    python agent.py --provider deepseek
    python agent.py --provider gemini --model gemini-2.5-pro
    python agent.py --provider custom --base-url http://localhost:11434/v1 --model llama3.1
"""

from __future__ import annotations

import argparse
import json
import sys

import anthropic
import openai
from dotenv import load_dotenv
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from .llm import PRESETS, MissingCredentialsError, Notice, Text, ToolCall, ToolResult, create_session, default_provider
from .llm.anthropic_backend import RefusalError

console = Console()


def render(event) -> None:
    if isinstance(event, Text):
        console.print(Markdown(event.text))
    elif isinstance(event, ToolCall):
        args = json.dumps(event.args, ensure_ascii=False) if event.args else ""
        console.print(f"[dim]⚙  {event.name}({args})[/dim]")
    elif isinstance(event, ToolResult) and not event.ok:
        console.print(f"[yellow]   ↳ {event.name} hata döndü: {event.preview}[/yellow]")
    elif isinstance(event, Notice):
        color = {"warning": "yellow", "error": "red"}.get(event.level, "blue")
        console.print(f"[{color}]{event.message}[/{color}]")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Uplift Agent — Akıllı Müşteri İletişim Motoru")
    parser.add_argument("--provider", choices=list(PRESETS), default=None, help="LLM sağlayıcısı")
    parser.add_argument("--model", default=None, help="Model adı (varsayılan: preset)")
    parser.add_argument("--base-url", default=None, help="OpenAI-uyumlu API adresi (custom için)")
    parser.add_argument(
        "--fallback-model", default=None,
        help='Ana model istek limitine takılırsa kullanılacak model (Gemini için varsayılan gemma-4-31b-it; "" kapatır)',
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    load_dotenv()
    args = _parse_args(argv)
    provider = args.provider or default_provider()
    try:
        session = create_session(provider, model=args.model, base_url=args.base_url, fallback_model=args.fallback_model)
    except (MissingCredentialsError, ValueError) as e:
        console.print(f"[red]{e}[/red]")
        sys.exit(1)

    console.print(
        Panel.fit(
            "[bold]Uplift Agent[/bold] — Akıllı Müşteri İletişim Motoru\n"
            "\"Herkese ulaşmak değil, doğru kişiye ulaşmak.\"\n\n"
            f"[dim]Sağlayıcı: {PRESETS[provider].label} · Model: {session.model}"
            + (f" (limit dolarsa {session.fallback_model})" if getattr(session, "fallback_model", None) else "")
            + "\n"
            "Örnek: Bu ay kime ulaşmalıyım? · Müşteri #4821 hakkında ne düşünüyorsun? · "
            "50.000 TL bütçem var, en iyi strateji ne?\nÇıkış: exit[/dim]",
            border_style="green",
        )
    )
    while True:
        try:
            user = console.input("[bold cyan]Sen ›[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print()
            break
        if not user:
            continue
        if user.lower() in {"exit", "quit", "çıkış", "q"}:
            break
        try:
            for event in session.send(user):
                render(event)
        except MissingCredentialsError as e:
            console.print(f"[red]{e}[/red]")
            sys.exit(1)
        except (anthropic.AuthenticationError, openai.AuthenticationError):
            console.print("[red]API anahtarı geçersiz.[/red] .env dosyasını kontrol edin.")
            sys.exit(1)
        except RefusalError as e:
            console.print(f"[red]{e}[/red]")
        except (anthropic.RateLimitError, openai.RateLimitError):
            console.print("[yellow]Hız limitine takıldı, biraz bekleyip tekrar deneyin.[/yellow]")
        except (anthropic.APIStatusError, openai.APIStatusError) as e:
            console.print(f"[red]API hatası ({e.status_code}): {e.message}[/red]")
        except (anthropic.APIConnectionError, openai.APIConnectionError):
            console.print("[red]Bağlantı hatası. İnternet bağlantısını veya base URL'i kontrol edin.[/red]")


if __name__ == "__main__":
    main()
