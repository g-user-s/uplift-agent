"""Sağlayıcıdan bağımsız sohbet arayüzü ve olay tipleri."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator, Protocol, Union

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

MAX_ITERATIONS = 12


@dataclass
class Text:
    text: str


@dataclass
class ToolCall:
    name: str
    args: dict = field(default_factory=dict)


@dataclass
class ToolResult:
    name: str
    ok: bool
    preview: str = ""


@dataclass
class Notice:
    level: str  # "info" | "warning" | "error"
    message: str


Event = Union[Text, ToolCall, ToolResult, Notice]


class ChatSession(Protocol):
    provider: str
    model: str

    def send(self, user_text: str) -> Iterator[Event]:
        """Kullanıcı mesajını gönderir, agent döngüsünü çalıştırır ve olayları sırayla üretir.

        Sohbet geçmişi oturumda tutulur. Tur bir hatayla biterse geçmiş tur öncesine geri alınır
        ve hata yeniden fırlatılır.
        """
        ...


class MissingCredentialsError(RuntimeError):
    """Seçilen sağlayıcı için API anahtarı bulunamadı."""


def is_error_result(result: str) -> bool:
    return result.startswith('{"hata"')
