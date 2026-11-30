"""Agent'ın çağırdığı 6 araç.

Araçlar ortak bir `AgentState` üzerinde çalışır ve Claude'a kısa JSON özetler
döner (tüm tabloyu değil). Bir adım eksikse (ör. model çalışmadan segment
istenirse) önceki adımlar otomatik çalıştırılır.
"""

from __future__ import annotations

import json
import re
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from anthropic import beta_tool

from . import config
from .data_generator import generate
from .model import TLearner
from .roi import compare_scenarios
from .segments import assign_segments

# Model girdisi olmayan, sadece değerlendirme için tutulan kolonlar
_HIDDEN_COLS = {"true_segment", "true_uplift"}


@dataclass
class AgentState:
    df: pd.DataFrame | None = None
    model: TLearner | None = None
    source: str | None = None
    thresholds: dict | None = None

    def reset(self) -> None:
        self.df = self.model = self.source = self.thresholds = None


_DEFAULT_STATE = AgentState()
_STATE: ContextVar[AgentState] = ContextVar("uplift_state", default=_DEFAULT_STATE)


def get_state() -> AgentState:
    """Geçerli oturumun durumu (Streamlit'te her kullanıcıya ayrı, CLI'da tek)."""
    return _STATE.get()


def use_state(state: AgentState) -> None:
    """Bu bağlamda (thread/istek) kullanılacak durumu ayarla."""
    _STATE.set(state)


def _dump(obj: object) -> str:
    return json.dumps(obj, ensure_ascii=False, default=float)


def _ensure_loaded() -> pd.DataFrame:
    if get_state().df is None:
        _load(None)
    return get_state().df


def _ensure_scored() -> pd.DataFrame:
    df = _ensure_loaded()
    if "uplift" not in df.columns:
        _run_model()
    return get_state().df


def _ensure_segmented() -> pd.DataFrame:
    df = _ensure_scored()
    if "segment" not in df.columns:
        _segment()
    return get_state().df


# --- Saf (LLM'siz) uygulamalar: testlerden de doğrudan çağrılır ---------------

def _load(path: str | None) -> dict:
    st = get_state()
    if path is None and st.df is not None:
        # Zaten yüklü veri varsa (ör. Streamlit'te üretilmiş) onu koru.
        return _summary(st.df, st.source)
    p = Path(path) if path else config.DEFAULT_DATA_PATH
    if p.exists():
        df = pd.read_csv(p)
        source = str(p)
    else:
        df = generate()
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(p, index=False)
        source = f"{p} (sentetik veri üretildi)"
    return set_dataframe(df, source)


def set_dataframe(df: pd.DataFrame, source: str) -> dict:
    """Veriyi oturuma yükler (önceki model/segmentler sıfırlanır) ve özet döner."""
    st = get_state()
    st.reset()
    st.df, st.source = df, source
    return _summary(df, source)


def _summary(df: pd.DataFrame, source: str | None) -> dict:
    visible = [c for c in df.columns if c not in _HIDDEN_COLS]
    num = df[[c for c in config.FEATURES if c != "channel_preference"]].describe().T[["mean", "min", "max"]]
    return {
        "kaynak": source,
        "musteri_sayisi": len(df),
        "kolonlar": visible,
        "ozellik_sayisi": len(config.FEATURES),
        "ozellik_ozet": num.round(2).to_dict(orient="index"),
        "kanal_tercihi": df["channel_preference"].value_counts().to_dict(),
        "gecmis_kampanya": {
            "teklif_alan": int(df["treatment"].sum()),
            "teklif_alan_donusum": round(float(df.loc[df.treatment == 1, "converted"].mean()), 4),
            "teklif_almayan_donusum": round(float(df.loc[df.treatment == 0, "converted"].mean()), 4),
        },
    }


def _run_model() -> dict:
    df = _ensure_loaded()
    df = df.drop(columns=["p_treat", "p_control", "uplift", "segment"], errors="ignore")
    model = TLearner().fit(df)
    get_state().df = df.join(model.predict(df))
    get_state().model = model
    u = get_state().df["uplift"]
    return {
        "model": "T-Learner (GradientBoosting x2)",
        **model.metrics_,
        "qini_yorumu": "pozitif → model, kampanyadan etkilenenleri rastgeleden iyi sıralıyor",
        "ortalama_uplift": round(float(u.mean()), 4),
        "uplift_dagilimi": u.describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).round(4).to_dict(),
        "en_onemli_ozellikler": model.feature_importance_.head(5).round(3).to_dict(),
    }


def _segment(
    persuadable_uplift: float | None = None,
    dnd_uplift: float | None = None,
    sure_thing_baseline: float | None = None,
) -> dict:
    df = _ensure_scored()
    th = {
        "persuadable_uplift": config.PERSUADABLE_UPLIFT if persuadable_uplift is None else persuadable_uplift,
        "dnd_uplift": config.DO_NOT_DISTURB_UPLIFT if dnd_uplift is None else dnd_uplift,
        "sure_thing_baseline": config.SURE_THING_BASELINE if sure_thing_baseline is None else sure_thing_baseline,
    }
    df["segment"] = assign_segments(df, **th)
    get_state().thresholds = th
    return _segment_summary(df, th)


def _segment_summary(df: pd.DataFrame, th: dict | None) -> dict:
    counts = df["segment"].value_counts().reindex(config.SEGMENTS, fill_value=0)
    out = {
        "esikler": th,
        "segmentler": {
            s: {
                "adet": int(counts[s]),
                "oran": round(counts[s] / len(df), 3),
                "ort_uplift": round(float(df.loc[df.segment == s, "uplift"].mean()), 4) if counts[s] else None,
                "ort_baz_olasilik": round(float(df.loc[df.segment == s, "p_control"].mean()), 4) if counts[s] else None,
            }
            for s in config.SEGMENTS
        },
        "tavsiye": {
            "Persuadable": "ulaş",
            "Sure Thing": "ulaşma — zaten alacak",
            "Lost Cause": "ulaşma — para israfı",
            "Do Not Disturb": "kesinlikle ulaşma — mesaj zarar veriyor",
        },
    }
    if "true_segment" in df.columns:
        out["sentetik_dogruluk"] = round(float((df["segment"] == df["true_segment"]).mean()), 3)
    return out


def _roi(budget_tl: float | None, cost_per_message: float | None, avg_order_value: float | None) -> dict:
    df = _ensure_segmented()
    return compare_scenarios(
        df,
        budget_tl=budget_tl,
        cost_per_message=cost_per_message or config.COST_PER_MESSAGE_TL,
        order_value=avg_order_value or config.AVG_ORDER_VALUE_TL,
    )


def _profile(sub: pd.DataFrame) -> dict:
    return {
        "adet": len(sub),
        "ort_yas": round(float(sub["age"].mean()), 1),
        "ort_musteri_suresi_ay": round(float(sub["tenure_months"].mean()), 1),
        "ort_aylik_harcama_tl": round(float(sub["monthly_spend"].mean()), 0),
        "ort_urun_sayisi": round(float(sub["num_products"].mean()), 2),
        "ort_memnuniyet": round(float(sub["satisfaction_score"].mean()), 2),
        "ort_churn_riski": round(float(sub["churn_risk_score"].mean()), 3),
        "son_kampanyaya_tepki_orani": round(float(sub["last_campaign_response"].mean()), 3),
        "kanal_tercihi": sub["channel_preference"].value_counts(normalize=True).round(3).to_dict(),
        "ort_uplift": round(float(sub["uplift"].mean()), 4),
        "ort_baz_olasilik": round(float(sub["p_control"].mean()), 4),
    }


def _strategy(segment: str | None) -> dict:
    df = _ensure_segmented()
    segs = [segment] if segment else config.SEGMENTS
    unknown = [s for s in segs if s not in config.SEGMENTS]
    if unknown:
        return {"hata": f"Bilinmeyen segment: {unknown}. Geçerli: {config.SEGMENTS}"}
    return {
        "genel_ortalama": _profile(df),
        "segment_profilleri": {s: _profile(df[df.segment == s]) for s in segs if (df.segment == s).any()},
        "not": "Bu profillerden yola çıkarak her segment için kanal, teklif ve zamanlama öner.",
    }


def _explain(customer_id: int) -> dict:
    df = _ensure_segmented()
    rows = df[df["customer_id"] == customer_id]
    if rows.empty:
        return {"hata": f"customer_id={customer_id} bulunamadı (1..{int(df.customer_id.max())})"}
    row = rows.iloc[0]
    feats = {c: (row[c].item() if hasattr(row[c], "item") else row[c]) for c in config.FEATURES}
    # Müşterinin en önemli sayısal özelliklerde ortalamadan sapması
    numeric = [c for c in config.FEATURES if c != "channel_preference"]
    imp = get_state().model.feature_importance_
    top = [c for c in imp.index if c in numeric][:5]
    deviations = {
        c: {
            "deger": feats[c],
            "genel_ort": round(float(df[c].mean()), 2),
            "z": round(float((row[c] - df[c].mean()) / (df[c].std() or 1)), 2),
        }
        for c in top
    }
    return {
        "customer_id": int(customer_id),
        "ozellikler": feats,
        "p_teklif_alirsa": round(float(row["p_treat"]), 4),
        "p_teklif_almazsa": round(float(row["p_control"]), 4),
        "uplift": round(float(row["uplift"]), 4),
        "segment": row["segment"],
        "uplift_yuzdelik_dilim": round(float((df["uplift"] < row["uplift"]).mean() * 100), 1),
        "belirleyici_ozellikler": deviations,
        "segment_ortalamasi": _profile(df[df.segment == row["segment"]]),
    }


_CUSTOMER_ID_RE = re.compile(r"(?:#\s*|m[üu]şteri\s*(?:no\.?|numaras[ıi])?\s*)(\d{1,7})", re.IGNORECASE)
_BUDGET_RE = re.compile(r"(\d{1,3}(?:[.\s]\d{3})+|\d+)(?:[,]\d+)?\s*(?:bin\s*)?(?:tl|₺|lira)", re.IGNORECASE)


def parse_question(question: str) -> tuple[list[int], float | None]:
    """Sorudaki müşteri numaralarını (#4821, "müşteri 4821") ve TL bütçesini ("50.000 TL", "50 bin TL") çıkarır."""
    ids = [int(m) for m in _CUSTOMER_ID_RE.findall(question)][:3]
    budget = None
    m = _BUDGET_RE.search(question)
    if m:
        budget = float(re.sub(r"[.\s]", "", m.group(1)))
        if re.search(r"bin", m.group(0), re.IGNORECASE):
            budget *= 1000
    return ids, budget


def context_snapshot(question: str) -> dict:
    """Araç çağıramayan modeller için: sorunun gerektirebileceği tüm araç çıktılarını tek seferde hazırlar.

    Mevcut segmentler (ve eşikler) korunur; sadece eksik adımlar çalıştırılır.
    """
    df = _ensure_segmented()
    st = get_state()
    ids, budget = parse_question(question)
    snap = {
        "veri": {"kaynak": st.source, "musteri_sayisi": len(df)},
        "model": dict(st.model.metrics_) if st.model else None,
        "segmentasyon": _segment_summary(df, st.thresholds),
        "roi": _roi(budget, None, None),
        "segment_profilleri": {s: _profile(df[df.segment == s]) for s in config.SEGMENTS if (df.segment == s).any()},
    }
    if ids:
        snap["sorulan_musteriler"] = [_explain(i) for i in ids]
    return snap


# --- Claude'a açılan araçlar ---------------------------------------------------

@beta_tool
def load_customers(path: str | None = None) -> str:
    """Müşteri verisini yükler ve özetler. Veri zaten yüklüyse onu özetler; hiç veri yoksa sentetik veri üretir.

    Args:
        path: CSV dosya yolu. Boş bırakılırsa mevcut/varsayılan veri kullanılır.
    """
    return _dump(_load(path))


@beta_tool
def run_uplift_model() -> str:
    """T-Learner uplift modelini eğitir ve her müşteri için uplift skoru hesaplar.

    Uplift = P(satın alma | teklif) - P(satın alma | teklif yok). Veri yüklenmemişse önce yükler.
    """
    return _dump(_run_model())


@beta_tool
def segment_customers(
    persuadable_uplift: float | None = None,
    dnd_uplift: float | None = None,
    sure_thing_baseline: float | None = None,
) -> str:
    """Müşterileri 4 segmente ayırır: Persuadable, Sure Thing, Lost Cause, Do Not Disturb.

    Kural: uplift >= persuadable_uplift → Persuadable; uplift <= dnd_uplift → Do Not Disturb;
    kalanlardan teklifsiz satın alma olasılığı >= sure_thing_baseline → Sure Thing, değilse Lost Cause.

    Args:
        persuadable_uplift: Persuadable eşiği (varsayılan 0.10).
        dnd_uplift: Do Not Disturb eşiği, negatif (varsayılan -0.05).
        sure_thing_baseline: Sure Thing için baz olasılık eşiği (varsayılan 0.50).
    """
    return _dump(_segment(persuadable_uplift, dnd_uplift, sure_thing_baseline))


@beta_tool
def calculate_roi(
    budget_tl: float | None = None,
    cost_per_message: float | None = None,
    avg_order_value: float | None = None,
) -> str:
    """Kampanya maliyet, beklenen ek gelir ve ROI projeksiyonu yapar.

    "Herkese gönder" ile "sadece Persuadable" senaryolarını karşılaştırır. Bütçe verilirse
    uplift'e göre sıralı, kâr getiren en iyi müşteri listesini bütçe dahilinde seçer.

    Args:
        budget_tl: Kampanya bütçesi (TL). Opsiyonel.
        cost_per_message: Mesaj başı maliyet (TL, varsayılan 5).
        avg_order_value: Ortalama sepet tutarı (TL, varsayılan 250).
    """
    return _dump(_roi(budget_tl, cost_per_message, avg_order_value))


@beta_tool
def generate_strategy(segment: str | None = None) -> str:
    """Segment profillerini (demografi, harcama, kanal tercihi, uplift) döner; strateji önerisi bunlara dayanır.

    Args:
        segment: "Persuadable", "Sure Thing", "Lost Cause" veya "Do Not Disturb". Boşsa hepsi.
    """
    return _dump(_strategy(segment))


@beta_tool
def explain_customer(customer_id: int) -> str:
    """Tek bir müşterinin özelliklerini, teklifli/teklifsiz satın alma olasılığını, uplift skorunu ve segmentini döner.

    Args:
        customer_id: Müşteri numarası.
    """
    return _dump(_explain(customer_id))


ALL_TOOLS = [
    load_customers,
    run_uplift_model,
    segment_customers,
    calculate_roi,
    generate_strategy,
    explain_customer,
]


TOOL_REGISTRY = {t.name: t for t in ALL_TOOLS}


def tool_schemas() -> list[dict]:
    """Sağlayıcıdan bağımsız şemalar: name, description, input_schema (JSON Schema)."""
    return [{"name": t.name, "description": t.description, "input_schema": t.input_schema} for t in ALL_TOOLS]


def call_tool(name: str, args: dict) -> str:
    """Aracı adıyla çalıştırır; hata olursa JSON hata mesajı döner (model düzeltebilsin diye)."""
    tool = TOOL_REGISTRY.get(name)
    if tool is None:
        return _dump({"hata": f"Bilinmeyen araç: {name}"})
    try:
        return str(tool.call(args or {}))
    except Exception as e:  # noqa: BLE001 — hatayı modele geri bildir
        return _dump({"hata": f"{type(e).__name__}: {e}"})
