"""Uplift Agent — Streamlit arayüzü.

Çalıştırma: streamlit run app.py
"""

from __future__ import annotations

import hashlib
import os

import altair as alt
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from uplift import config, tools
from uplift.data_generator import generate
from uplift.llm import PRESETS, MissingCredentialsError, Notice, Text, ToolCall, ToolResult, create_session, default_provider
from uplift.model import TLearner
from uplift.roi import compare_scenarios

load_dotenv()
st.set_page_config(page_title="Uplift Agent", page_icon="🎯", layout="wide")


def _secrets_to_env() -> None:
    """Streamlit Cloud secrets'larını (kök seviyedeki anahtarlar) ortam değişkenine kopyalar.

    Böylece `uplift/llm/presets.py` hem yerelde (.env) hem Cloud'da aynı şekilde `os.getenv` ile okur.
    Ortamda zaten tanımlı değerler ezilmez. secrets.toml yoksa sessizce geçer.
    """
    try:
        items = dict(st.secrets)
    except Exception:  # noqa: BLE001 — secrets dosyası yok
        return
    for k, v in items.items():
        if isinstance(v, (str, int, float, bool)) and k not in os.environ:
            os.environ[k] = str(v)


_secrets_to_env()
# Sunucunun kendi anahtarıyla oturum başına en fazla bu kadar mesaj (0 = sınırsız).
# Ziyaretçi kendi anahtarını girerse sınır uygulanmaz.
DEMO_MAX_MESSAGES = int(os.getenv("DEMO_MAX_MESSAGES", "10"))

BLUE = "#257de0"  # tek seri rengi (referans paletin 1. slotu)
MUTED = "#8a8a8a"
SEGMENT_ADVICE = {
    "Persuadable": "Ulaş — mesaj satın almayı tetikliyor",
    "Sure Thing": "Ulaşma — zaten alacak (sadakat programı)",
    "Lost Cause": "Ulaşma — mesaj işe yaramıyor",
    "Do Not Disturb": "Kesinlikle ulaşma — opt-out listesi",
}
FEATURE_LABELS = {
    "age": "Yaş", "tenure_months": "Müşteri süresi (ay)", "monthly_spend": "Aylık harcama (TL)",
    "num_products": "Ürün sayısı", "last_campaign_response": "Son kampanyaya tepki", "channel_preference": "Kanal tercihi",
    "churn_risk_score": "Kayıp riski", "satisfaction_score": "Memnuniyet (1-10)",
}
EXAMPLES = [
    "Bu ay kime ulaşmalıyım?",
    "Müşteri #4821 hakkında ne düşünüyorsun?",
    "50.000 TL bütçem var, en iyi strateji ne?",
]


# --- Oturum durumu -----------------------------------------------------------

if "agent_state" not in st.session_state:
    st.session_state.agent_state = tools.AgentState()
    st.session_state.chat = []  # [{"role", "content", "tools": [...]}]
    st.session_state.data_key = None
    st.session_state.server_msgs = 0
tools.use_state(st.session_state.agent_state)  # araçlar bu kullanıcının verisiyle çalışır


@st.cache_resource(show_spinner="Uplift modeli eğitiliyor...")
def fit_model(n: int, seed: int) -> tuple[pd.DataFrame, TLearner]:
    df = generate(n=n, seed=seed)
    model = TLearner().fit(df)
    return df.join(model.predict(df)), model


def num(x: float) -> str:
    """Türkçe binlik ayraç: 12.345"""
    return f"{x:,.0f}".replace(",", ".")


def tl(x: float) -> str:
    return f"{num(x)} TL"


# --- Kenar çubuğu --------------------------------------------------------------

with st.sidebar:
    st.title("🎯 Uplift Agent")
    st.caption("Herkese ulaşmak değil, doğru kişiye ulaşmak.")

    st.subheader("Veri")
    c1, c2 = st.columns(2)
    n = c1.number_input("Müşteri sayısı", 1_000, 50_000, 10_000, step=1_000)
    seed = c2.number_input("Seed", 0, 10_000, 42)

    st.subheader("Segment eşikleri")
    th_p = st.slider("Persuadable: uplift ≥", 0.0, 0.40, config.PERSUADABLE_UPLIFT, 0.01)
    th_d = st.slider("Do Not Disturb: uplift ≤", -0.40, 0.0, config.DO_NOT_DISTURB_UPLIFT, 0.01)
    th_s = st.slider("Sure Thing: baz olasılık ≥", 0.0, 1.0, config.SURE_THING_BASELINE, 0.05)

    st.subheader("Ekonomi")
    cost = st.number_input("Mesaj maliyeti (TL)", 0.1, 100.0, config.COST_PER_MESSAGE_TL, 0.5)
    aov = st.number_input("Ortalama sepet (TL)", 1.0, 10_000.0, config.AVG_ORDER_VALUE_TL, 10.0)
    budget = st.number_input("Bütçe (TL)", 0.0, 1_000_000.0, 50_000.0, 5_000.0)

    st.subheader("LLM")
    keys = list(PRESETS)
    provider = st.selectbox(
        "Sağlayıcı", keys, index=keys.index(default_provider()) if default_provider() in keys else 0,
        format_func=lambda k: PRESETS[k].label,
    )
    preset = PRESETS[provider]
    model_name = st.text_input("Model", value=preset.default_model, key=f"model_{provider}")
    base_url = None
    if preset.backend == "openai":
        base_url = st.text_input(
            "Base URL", value=preset.base_url or "", key=f"url_{provider}",
            placeholder="https://api.openai.com/v1" if provider == "openai" else "http://localhost:11434/v1",
        ) or None
    fallback_model = None
    if preset.backend == "openai":
        fallback_model = st.text_input(
            "Yedek model (limit dolarsa)", value=os.getenv("LLM_FALLBACK_MODEL", preset.fallback_model or ""),
            key=f"fb_{provider}",
            help="Ana model istek limitine (HTTP 429) takılırsa yanıt bu modelle üretilir. Boş bırakılırsa kapalı.",
        )
    api_key = st.text_input(
        "API anahtarı", type="password", key=f"key_{provider}",
        help=f"Boş bırakılırsa {preset.api_key_env} ortam değişkeni kullanılır. Anahtar diske yazılmaz.",
    ) or None


# --- Veri ve segmentler --------------------------------------------------------

state = tools.get_state()
data_key = (int(n), int(seed))
if st.session_state.data_key != data_key or state.df is None or state.model is None:
    scored, model = fit_model(*data_key)
    tools.set_dataframe(scored.copy(), f"sentetik ({n} müşteri, seed={seed})")
    state.model = model
    st.session_state.data_key = data_key
seg_info = tools._segment(th_p, th_d, th_s)  # kenar çubuğundaki eşikler dashboard için esas
df = state.df
roi = compare_scenarios(df, budget_tl=budget or None, cost_per_message=cost, order_value=aov)
everyone, smart = roi["senaryolar"][0], roi["senaryolar"][1]

tab_dash, tab_chat, tab_cust = st.tabs(["📊 Dashboard", "💬 Agent", "🔎 Müşteri"])

# --- Dashboard -------------------------------------------------------------------

with tab_dash:
    k1, k2, k3, k4 = st.columns(4)
    n_pers = seg_info["segmentler"]["Persuadable"]["adet"]
    kpi = dict(delta_color="off", delta_arrow="off", border=True)
    k1.metric("Müşteri", num(len(df)), "sentetik veri", **kpi)
    k2.metric("Ulaşılacak (Persuadable)", num(n_pers), f"toplamın %{100 * n_pers / len(df):.0f}'i", **kpi)
    k3.metric("Maliyet tasarrufu", tl(roi["tasarruf_tl"]), f"%{roi['maliyet_dususu_yuzde'] or 0:.0f} daha az", **kpi)
    k4.metric("ROI (sadece Persuadable)", f"{smart['roi'] or 0:.1f}x", f"herkese gönder: {everyone['roi'] or 0:.1f}x", **kpi)

    left, right = st.columns(2)
    with left:
        st.markdown("**Segment dağılımı**")
        seg_df = pd.DataFrame([
            {"Segment": s, "Adet": v["adet"], "Etiket": num(v["adet"]), "Oran": 100 * v["oran"],
             "Ort. uplift": v["ort_uplift"], "Öneri": SEGMENT_ADVICE[s]}
            for s, v in seg_info["segmentler"].items()
        ])
        base = alt.Chart(seg_df).encode(
            y=alt.Y("Segment:N", sort=config.SEGMENTS, title=None),
            x=alt.X("Adet:Q", title="Müşteri sayısı", axis=alt.Axis(grid=True, gridOpacity=0.3, format="~s")),
            tooltip=[
                "Segment", alt.Tooltip("Etiket:N", title="Adet"), alt.Tooltip("Oran:Q", format=".1f", title="Oran (%)"),
                alt.Tooltip("Ort. uplift:Q", format="+.3f"), "Öneri",
            ],
        )
        bars = base.mark_bar(color=BLUE, cornerRadiusEnd=4, height=22)
        labels = base.mark_text(align="left", dx=6).encode(text="Etiket:N")
        st.altair_chart((bars + labels).properties(height=220), width="stretch")

    with right:
        st.markdown("**Uplift dağılımı** · kesikli çizgiler segment eşikleri")
        hist = alt.Chart(df[["uplift"]]).mark_bar(color=BLUE, cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
            x=alt.X("uplift:Q", bin=alt.Bin(maxbins=50), title="Uplift (teklifli − teklifsiz satın alma olasılığı)"),
            y=alt.Y("count():Q", title="Müşteri", axis=alt.Axis(format="~s")),
            tooltip=[alt.Tooltip("uplift:Q", bin=alt.Bin(maxbins=50), title="Uplift aralığı", format="+.2f"), alt.Tooltip("count():Q", title="Müşteri")],
        )
        rules_df = pd.DataFrame({"x": [th_d, th_p], "Eşik": ["Do Not Disturb ≤", "Persuadable ≥"]})
        rules = alt.Chart(rules_df).mark_rule(color=MUTED, strokeDash=[4, 4], strokeWidth=2).encode(
            x="x:Q", tooltip=["Eşik", alt.Tooltip("x:Q", format="+.2f", title="Değer")]
        )
        rule_labels = alt.Chart(rules_df.assign(t=["DND", "Persuadable"])).mark_text(
            align="left", dx=4, dy=-4, color=MUTED, fontSize=11
        ).encode(x="x:Q", y=alt.value(8), text="t:N")
        st.altair_chart((hist + rules + rule_labels).properties(height=220), width="stretch")

    st.dataframe(
        seg_df.drop(columns=["Etiket"]), hide_index=True, width="stretch",
        column_config={
            "Adet": st.column_config.NumberColumn(format="localized"),
            "Oran": st.column_config.NumberColumn("Oran (%)", format="%.1f"),
            "Ort. uplift": st.column_config.NumberColumn(format="%+.3f"),
        },
    )

    st.markdown(f"**Kampanya senaryoları** · mesaj {tl(cost)}, sepet {tl(aov)}")
    short = ["Herkese gönder", "Sadece Persuadable", "Bütçe planı"]
    sc_df = pd.DataFrame([
        {
            "Senaryo": s["senaryo"], "Kısa": short[i], "Etiket": tl(s["net_kazanc_tl"]), "Hedeflenen": s["hedeflenen_musteri"], "Maliyet (TL)": s["maliyet_tl"],
            "Ek dönüşüm": s["beklenen_ek_donusum"], "Ek gelir (TL)": s["beklenen_ek_gelir_tl"],
            "Net kazanç (TL)": s["net_kazanc_tl"], "ROI": s["roi"],
        }
        for i, s in enumerate(roi["senaryolar"])
    ])
    sc_base = alt.Chart(sc_df).encode(
        y=alt.Y("Kısa:N", sort=None, title=None, axis=alt.Axis(labelLimit=200)),
        x=alt.X("Net kazanç (TL):Q", title="Net kazanç (TL)", axis=alt.Axis(grid=True, gridOpacity=0.3, format="~s")),
        tooltip=["Senaryo", alt.Tooltip("Etiket:N", title="Net kazanç"), alt.Tooltip("ROI:Q", format=".1f")],
    )
    st.altair_chart(
        (sc_base.mark_bar(color=BLUE, cornerRadiusEnd=4, height=22)
         + sc_base.mark_text(align="left", dx=6).encode(text="Etiket:N"))
        .properties(height=alt.Step(40)),
        width="stretch",
    )
    st.dataframe(
            sc_df.drop(columns=["Kısa", "Etiket"]), hide_index=True, width="stretch",
            column_config={c: st.column_config.NumberColumn(format="localized") for c in sc_df.columns if c not in ("Senaryo", "Kısa", "Etiket", "ROI")}
            | {"ROI": st.column_config.NumberColumn(format="%.1fx")},
    )

    if budget:
        bud = roi["senaryolar"][2]
        chosen = (
            df[(df.uplift > 0) & (df.uplift * aov > cost)]
            .sort_values("uplift", ascending=False)
            .head(int(budget // cost))
        )
        st.caption(
            f"Bütçe planı: {num(bud['hedeflenen_musteri'])} müşteri, {tl(bud['maliyet_tl'])} harcama; "
            f"{tl(bud['kullanilmayan_butce_tl'])} kullanılmadı çünkü kalan müşterilerde beklenen ek gelir mesaj maliyetini karşılamıyor."
        )
        st.download_button(
            "Hedef listesini indir (CSV)",
            chosen[["customer_id", "segment", "uplift", "p_treat", "p_control", "channel_preference"]].to_csv(index=False),
            file_name="hedef_liste.csv", mime="text/csv",
        )

# --- Agent sohbeti ----------------------------------------------------------------

def _session_key() -> str:
    raw = f"{provider}|{model_name}|{base_url}|{fallback_model}|{api_key or ''}"
    return hashlib.sha256(raw.encode()).hexdigest()


def friendly_error(e: Exception) -> str:
    """API hatasını kullanıcının anlayacağı dile çevirir."""
    status = getattr(e, "status_code", None)
    if status == 429:
        msg = "Sağlayıcının istek limiti doldu (429). Biraz bekleyip tekrar dene"
    elif status is not None and status >= 500:
        msg = f"Sağlayıcı şu an yoğun ya da hata veriyor ({status}). Biraz sonra tekrar dene"
    elif status in (401, 403):
        return "API anahtarı geçersiz ya da bu modele erişim yok. Kenar çubuğundaki anahtarı kontrol et."
    elif status == 404:
        return f"Model bulunamadı: `{model_name}`. Kenar çubuğundaki model adını kontrol et."
    elif isinstance(e, ConnectionError) or "Connection" in type(e).__name__ or "Timeout" in type(e).__name__:
        msg = "Sağlayıcıya bağlanılamadı. Biraz sonra tekrar dene"
    else:
        return f"LLM hatası: {type(e).__name__}: {e}"
    hint = " ya da kenar çubuğundan başka bir model seç." if not fallback_model else " (yedek model de yanıt veremedi)."
    return msg + hint


def get_session():
    key = _session_key()
    if st.session_state.get("llm_key") != key:
        st.session_state.llm = create_session(
            provider, model=model_name or None, api_key=api_key, base_url=base_url, fallback_model=fallback_model
        )
        st.session_state.llm_key = key
        if st.session_state.chat:
            st.session_state.chat.append({"role": "assistant", "content": "_LLM ayarı değişti; yeni sohbet başladı._", "tools": []})
    return st.session_state.llm


with tab_chat:
    # Kullanıcı anahtar girmediyse sunucudaki (env / Cloud secrets) anahtar kullanılır.
    server_key = api_key is None and bool(os.getenv(preset.api_key_env))
    limited = server_key and DEMO_MAX_MESSAGES > 0
    remaining = max(DEMO_MAX_MESSAGES - st.session_state.server_msgs, 0)
    if api_key:
        key_note = "kendi anahtarın"
    elif limited:
        key_note = f"sunucu anahtarı · kalan {remaining}/{DEMO_MAX_MESSAGES} mesaj"
    elif server_key:
        key_note = "sunucu anahtarı"
    else:
        key_note = "⚠ anahtar yok — kenar çubuğundaki LLM bölümüne API anahtarını gir"
    st.caption(
        f"Sağlayıcı: **{preset.label}** · Model: `{model_name or '—'}`"
        + (f" (limit dolarsa `{fallback_model}`)" if fallback_model else "")
        + f" · {key_note} · "
        "Agent, dashboard'daki veriyle çalışır."
    )
    for m in st.session_state.chat:
        with st.chat_message(m["role"]):
            if m.get("tools"):
                with st.expander(f"⚙ {len(m['tools'])} araç çağrısı"):
                    st.code("\n".join(m["tools"]), language=None)
            st.markdown(m["content"])

    cols = st.columns(len(EXAMPLES))
    clicked = next((q for c, q in zip(cols, EXAMPLES) if c.button(q, width="stretch")), None)
    prompt = st.chat_input("Bir soru sor...") or clicked

    if prompt and limited and remaining == 0:
        st.warning(
            f"Bu demoda sunucu anahtarıyla oturum başına {DEMO_MAX_MESSAGES} mesaj sınırı doldu. "
            "Devam etmek için kenar çubuğuna kendi API anahtarını gir."
        )
        prompt = None

    if prompt:
        st.session_state.chat.append({"role": "user", "content": prompt, "tools": []})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            texts, calls = [], []
            try:
                session = get_session()
                with st.status("Düşünüyor...", expanded=False) as status:
                    for ev in session.send(prompt):
                        if isinstance(ev, ToolCall):
                            line = f"{ev.name}({', '.join(f'{k}={v}' for k, v in ev.args.items())})"
                            calls.append(line)
                            status.update(label=f"⚙ {ev.name}")
                            status.write(line)
                        elif isinstance(ev, ToolResult) and not ev.ok:
                            status.write(f"↳ hata: {ev.preview}")
                        elif isinstance(ev, Text):
                            texts.append(ev.text)
                        elif isinstance(ev, Notice):
                            texts.append(f"_{ev.message}_")
                    status.update(label=f"Tamamlandı · {len(calls)} araç çağrısı", state="complete")
                if limited:  # sadece başarılı yanıtlar sınırdan düşer
                    st.session_state.server_msgs += 1
                answer = "\n\n".join(texts) or "_(boş yanıt)_"
                st.markdown(answer)
                st.session_state.chat.append({"role": "assistant", "content": answer, "tools": calls})
            except (MissingCredentialsError, ValueError) as e:
                st.error(str(e))
                st.session_state.chat.pop()
            except Exception as e:  # noqa: BLE001 — API hatasını kullanıcıya göster
                st.error(friendly_error(e))
                st.session_state.chat.pop()

    if st.session_state.chat and st.button("Sohbeti temizle"):
        st.session_state.chat = []
        st.session_state.pop("llm_key", None)
        st.rerun()

# --- Müşteri detayı -----------------------------------------------------------------

with tab_cust:
    cid = st.number_input("Müşteri numarası", 1, int(df.customer_id.max()), min(4821, int(df.customer_id.max())))
    info = tools._explain(int(cid))
    if "hata" in info:
        st.error(info["hata"])
    else:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Segment", info["segment"])
        m2.metric("Teklif alırsa", f"%{100 * info['p_teklif_alirsa']:.1f}")
        m3.metric("Teklif almazsa", f"%{100 * info['p_teklif_almazsa']:.1f}")
        m4.metric("Uplift", f"{info['uplift']:+.3f}", f"müşterilerin %{info['uplift_yuzdelik_dilim']:.0f}'inden yüksek", delta_color="off", delta_arrow="off")
        st.info(SEGMENT_ADVICE[info["segment"]])
        feat = pd.DataFrame([
            {"Özellik": FEATURE_LABELS.get(k, k), "Müşteri": v, "Genel ortalama": round(float(df[k].mean()), 2) if k != "channel_preference" else df[k].mode()[0]}
            for k, v in info["ozellikler"].items()
        ])
        st.dataframe(feat.astype(str), hide_index=True, width="stretch")
