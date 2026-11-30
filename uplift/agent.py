"""Uplift Agent — terminal sohbet arayüzü.

Claude, `tools.py` içindeki araçları SDK Tool Runner ile çağırır. Sohbet
geçmişi turlar arasında korunur.
"""

from __future__ import annotations

import json
import sys

import anthropic
from anthropic.types.beta import BetaMessageParam
from dotenv import load_dotenv
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from . import config
from .tools import ALL_TOOLS

SYSTEM_PROMPT = """Sen Uplift Agent'sın: bir pazarlama ekibine kampanyada KİME ulaşılması gerektiğini söyleyen analistsin.

Temel fikir: "Satın alır mı?" değil, "mesaj yüzünden mi satın alır?" sorusu. Uplift = P(satın alma | teklif) − P(satın alma | teklif yok).

Segmentler:
- Persuadable: sadece teklif alırsa satın alır → hedef kitle.
- Sure Thing: teklif olmadan da alır → mesaj para israfı; sadakat programı gibi mesaj dışı yollar önerilebilir.
- Lost Cause: hiçbir şekilde almaz → mesaj para israfı.
- Do Not Disturb: mesaj alınca vazgeçer → aktif zarar; opt-out listesine alınmalı.

Çalışma kuralları:
- Tüm sayıları araçlardan al; asla sayı uydurma. Gerekli adım eksikse ilgili aracı çağır.
- Kullanıcı bir müşteri numarası sorarsa explain_customer'ı kullan; bütçe verirse calculate_roi'yi budget_tl ile çağır.
- Strateji önerirken generate_strategy'nin döndüğü profillere (kanal tercihi, harcama, churn riski) dayan.
- Yanıtlar Türkçe, kısa ve net olsun: önce sonuç, sonra 3-6 maddelik gerekçe/öneri. Para birimlerini TL ile yaz.
- Model sınırlarını dürüstçe belirt (ör. sentetik veri, tahmini olasılıklar)."""

console = Console()


NO_CREDENTIALS_MSG = (
    "[red]Anthropic kimlik bilgisi bulunamadı.[/red] .env dosyasına ANTHROPIC_API_KEY ekleyin "
    "(bkz. .env.example) veya `ant auth login` çalıştırın."
)


def _client() -> anthropic.Anthropic:
    return anthropic.Anthropic()


def run_turn(client: anthropic.Anthropic, history: list[BetaMessageParam]) -> None:
    """Son kullanıcı mesajı için agent döngüsünü çalıştırır; geçmişi yerinde günceller."""
    runner = client.beta.messages.tool_runner(
        model=config.MODEL_NAME,
        max_tokens=16000,
        system=SYSTEM_PROMPT,
        tools=ALL_TOOLS,
        messages=list(history),
        thinking={"type": "adaptive"},
        output_config={"effort": "medium"},
        cache_control={"type": "ephemeral"},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        max_iterations=12,
    )
    message = None
    for message in runner:
        if message.stop_reason == "refusal":
            console.print("[red]Model bu isteği yanıtlamayı reddetti.[/red]")
            _rollback(history)
            return
        # Tüm içeriği (thinking blokları dahil) olduğu gibi geçmişe ekle.
        history.append({"role": "assistant", "content": message.content})
        for block in message.content:
            if block.type == "text" and block.text.strip():
                console.print(Markdown(block.text))
            elif block.type == "tool_use":
                args = json.dumps(block.input, ensure_ascii=False) if block.input else ""
                console.print(f"[dim]⚙  {block.name}({args})[/dim]")
        tool_response = runner.generate_tool_call_response()  # önbellekli; araçlar iki kez çalışmaz
        if tool_response is not None:
            history.append(tool_response)
    if message is not None and message.stop_reason == "max_tokens":
        console.print("[yellow]Yanıt uzunluk sınırına takıldı.[/yellow]")


def main() -> None:
    load_dotenv()
    client = _client()
    history: list[BetaMessageParam] = []
    console.print(
        Panel.fit(
            "[bold]Uplift Agent[/bold] — Akıllı Müşteri İletişim Motoru\n"
            "\"Herkese ulaşmak değil, doğru kişiye ulaşmak.\"\n\n"
            "[dim]Örnek: Bu ay kime ulaşmalıyım? · Müşteri #4821 hakkında ne düşünüyorsun? · "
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
        history.append({"role": "user", "content": user})
        try:
            run_turn(client, history)
        except anthropic.AuthenticationError:
            console.print("[red]API anahtarı geçersiz.[/red] .env dosyasındaki ANTHROPIC_API_KEY'i kontrol edin.")
            sys.exit(1)
        except TypeError as e:
            # SDK, hiç kimlik bilgisi yoksa ilk istekte TypeError fırlatır.
            if "authentication method" not in str(e):
                raise
            console.print(NO_CREDENTIALS_MSG)
            sys.exit(1)
        except anthropic.RateLimitError:
            console.print("[yellow]Hız limitine takıldı, biraz bekleyip tekrar deneyin.[/yellow]")
            _rollback(history)
        except anthropic.APIStatusError as e:
            console.print(f"[red]API hatası ({e.status_code}): {e.message}[/red]")
            _rollback(history)
        except anthropic.APIConnectionError:
            console.print("[red]Bağlantı hatası. İnternet bağlantısını kontrol edin.[/red]")
            _rollback(history)


def _rollback(history: list[BetaMessageParam]) -> None:
    """Başarısız turdan kalan mesajları son kullanıcı metnine kadar geri al."""
    while history:
        last = history.pop()
        if last["role"] == "user" and isinstance(last["content"], str):
            break


if __name__ == "__main__":
    main()
