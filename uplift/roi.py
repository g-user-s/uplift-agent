"""Kampanya maliyet / gelir / ROI hesapları."""

from __future__ import annotations

import pandas as pd

from . import config


def _scenario(name: str, targeted: pd.DataFrame, cost_per_message: float, order_value: float) -> dict:
    n = len(targeted)
    cost = n * cost_per_message
    incremental_conversions = float(targeted["uplift"].sum())
    incremental_revenue = incremental_conversions * order_value
    return {
        "senaryo": name,
        "hedeflenen_musteri": n,
        "maliyet_tl": round(cost, 2),
        "beklenen_ek_donusum": round(incremental_conversions, 1),
        "beklenen_ek_gelir_tl": round(incremental_revenue, 2),
        "net_kazanc_tl": round(incremental_revenue - cost, 2),
        "roi": round((incremental_revenue - cost) / cost, 2) if cost else None,
    }


def compare_scenarios(
    scored: pd.DataFrame,
    budget_tl: float | None = None,
    cost_per_message: float = config.COST_PER_MESSAGE_TL,
    order_value: float = config.AVG_ORDER_VALUE_TL,
) -> dict:
    """`scored` en az `uplift` ve `segment` kolonlarını içermeli."""
    scenarios = [
        _scenario("Herkese gönder", scored, cost_per_message, order_value),
        _scenario("Sadece Persuadable", scored[scored["segment"] == "Persuadable"], cost_per_message, order_value),
    ]
    result: dict = {"varsayimlar": {"mesaj_maliyeti_tl": cost_per_message, "ortalama_sepet_tl": order_value}}

    if budget_tl is not None:
        max_n = int(budget_tl // cost_per_message)
        ranked = scored[scored["uplift"] > 0].sort_values("uplift", ascending=False)
        # Sadece kâr getirenleri al (beklenen ek gelir > mesaj maliyeti)
        ranked = ranked[ranked["uplift"] * order_value > cost_per_message]
        chosen = ranked.head(max_n)
        sc = _scenario(f"Bütçe {budget_tl:,.0f} TL (uplift sıralı)", chosen, cost_per_message, order_value)
        sc["kullanilmayan_butce_tl"] = round(budget_tl - sc["maliyet_tl"], 2)
        sc["segment_dagilimi"] = chosen["segment"].value_counts().to_dict()
        scenarios.append(sc)
        result["butce_listesi_customer_ids_ilk20"] = chosen["customer_id"].head(20).tolist()

    base, smart = scenarios[0], scenarios[1]
    result["senaryolar"] = scenarios
    result["tasarruf_tl"] = round(base["maliyet_tl"] - smart["maliyet_tl"], 2)
    result["maliyet_dususu_yuzde"] = (
        round(100 * result["tasarruf_tl"] / base["maliyet_tl"], 1) if base["maliyet_tl"] else None
    )
    return result
