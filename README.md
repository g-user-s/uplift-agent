# Uplift Agent — Akıllı Müşteri İletişim Motoru

> "Herkese ulaşmak değil, doğru kişiye ulaşmak."

---

## Canlı Demo

🔗 **Demo:** [uplift-agent.streamlit.app](https://uplift-agent.streamlit.app/)

Demoda dashboard ve müşteri sekmesi anahtarsız çalışır. Agent sohbeti için kenar çubuğuna kendi API anahtarınızı girin (Anthropic, OpenAI, DeepSeek, Gemini veya OpenAI-uyumlu herhangi bir servis); anahtar sadece tarayıcı oturumunuzda tutulur.

<details>
<summary>Streamlit Community Cloud'a deploy</summary>

1. [share.streamlit.io](https://share.streamlit.io) → GitHub ile giriş → **Create app**
2. Repository `g-user-s/uplift-agent`, branch `main`, main file `app.py`
3. **Advanced settings** → Python 3.12
4. (Opsiyonel) **Secrets** — `.streamlit/secrets.toml.example`'daki gibi bir sağlayıcı anahtarı. ⚠️ Buraya konan anahtarı demo linkini açan herkes kullanabilir; `DEMO_MAX_MESSAGES` (varsayılan 10) oturum başına mesaj sayısını sınırlar. Ziyaretçi kendi anahtarını girerse sınır uygulanmaz.
5. **Deploy** → `https://<isim>.streamlit.app`

</details>

---

## Projenin Özü

Bir kampanya başlatmadan önce şu soruyu soruyoruz:

> **Bu müşteriyle iletişime geçersek ne kazanırız — geçmezsek ne kaybederiz?**

Geleneksel pazarlama bu soruyu sormaz. Herkese mesaj atar. Uplift Agent ise bu soruyu her müşteri için ayrı ayrı yanıtlar.

---

## Problem: Neden "Herkese Mesaj At" Yanlış?

Bir kampanyada 4 tip müşteri vardır:

```
┌─────────────────────┬──────────────────────────────────────────────┐
│ GRUP                │ AÇIKLAMA                                     │
├─────────────────────┼──────────────────────────────────────────────┤
│ Persuadables        │ Sadece teklif alırsa satın alır → HEDEF KİTLE│
│ Sure Things         │ Zaten alacak, mesaja gerek yok → PARA İSRAFI │
│ Lost Causes         │ Hiçbir şekilde almaz → PARA İSRAFI           │
│ Do Not Disturbs     │ Mesaj alınca kaçar → AKTİF ZARAR             │
└─────────────────────┴──────────────────────────────────────────────┘
```

**Geleneksel model** sadece "satın alır mı?" sorusunu sorar.
**Uplift modeli** "mesaj yüzünden mi satın alır?" sorusunu sorar.

Fark: Milyonlarca TL bütçe tasarrufu ve daha yüksek dönüşüm.

---

## Çözüm: Uplift Agent

Üç katmanlı bir yapı:

```
┌─────────────────────────────────────────────────────┐
│                    UPLIFT AGENT                     │
│      (LLM Beyni: Claude / GPT / DeepSeek / Gemini)  │
│                                                     │
│  "Hangi müşteri Persuadable? Neden? Nasıl iletişim?"│
└──────────────────┬──────────────────────────────────┘
                   │ araçları çağırır
    ┌──────────────┼──────────────┐
    ▼              ▼              ▼
┌────────┐   ┌──────────┐  ┌──────────────┐
│  VERİ  │   │  UPLIFT  │  │   RAPOR &    │
│ YÜKLE  │   │  MODELİ  │  │  STRATEJİ   │
│        │   │ (ML/AI)  │  │  ÜRETİCİ    │
└────────┘   └──────────┘  └──────────────┘
```

### Agent'ın Araçları (Tools)

| Tool | Ne Yapar |
|------|----------|
| `load_customers` | Müşteri verisini yükler ve özetler |
| `run_uplift_model` | Her müşteri için uplift skoru hesaplar |
| `segment_customers` | 4 gruba ayırır (Persuadable, Sure Thing vs.) |
| `calculate_roi` | Kampanya için bütçe & ROI projeksiyonu yapar |
| `generate_strategy` | Her segment için iletişim stratejisi üretir |
| `explain_customer` | Belirli bir müşteri hakkında doğal dilde açıklar |

### Agent Nasıl Düşünür?

```
Kullanıcı: "Bu ay kampanya yapacağız, 10.000 müşterimiz var."

Agent:
  1. Veriyi yükle → 10.000 müşteri, 12 özellik
  2. Uplift modelini çalıştır → her müşteriye skor ata
  3. Segmentlere ayır:
       - 2.100 Persuadable  ← bunlara ulaş
       - 3.400 Sure Thing   ← ulaşma, zaten alacak
       - 3.800 Lost Cause   ← ulaşma, para israfı
       -   700 Do Not Disturb ← kesinlikle ulaşma
  4. ROI hesapla:
       - Herkese ulaşsaydın: 10.000 × 5 TL = 50.000 TL maliyet
       - Agent ile: 2.100 × 5 TL = 10.500 TL maliyet
       - Tasarruf: 39.500 TL | Dönüşüm artışı: +34%
  5. Strateji üret:
       - Persuadables için: SMS + özel indirim
       - Sure Things için: sadakat programı (mesaj değil)
       - Do Not Disturbs için: opt-out listesi
```

---

## Teknik Mimari

```
agent.py               # Kısayol: python agent.py
app.py                 # Streamlit arayüzü: streamlit run app.py
uplift/
├── agent.py           # CLI agent (--provider / --model / --base-url)
├── llm/               # Çoklu LLM: ortak olay akışı, presetler, Anthropic + OpenAI-uyumlu backend
├── tools.py           # 6 araç: veri, model, segment, ROI, strateji, açıklama (oturum başına durum)
├── model.py           # Uplift modeli (T-Learner: iki ayrı GradientBoosting) + Qini
├── segments.py        # 4 segment kuralı
├── roi.py             # Maliyet / ek gelir / ROI + bütçe kısıtlı hedefleme
├── data_generator.py  # Gerçekçi sentetik müşteri verisi (gizli gerçek segment ile)
└── config.py          # Eşikler, mesaj maliyeti, sepet tutarı, model adı
tests/                 # pytest — API anahtarı gerektirmez
requirements.txt
.env.example           # API anahtarları, LLM_PROVIDER / LLM_MODEL / LLM_BASE_URL
```

### Uplift Modeli: T-Learner

İki ayrı model eğitilir:
- **T model**: Teklif alan müşterilerin satın alma olasılığı
- **C model**: Teklif almayan müşterilerin satın alma olasılığı
- **Uplift skoru** = T(müşteri) - C(müşteri)

```
Uplift ≥ +0.10                       → Persuadable    (iletişim kur)
Uplift ≤ −0.05                       → Do Not Disturb (kesinlikle kurma)
Diğerleri, P(C) ≥ 0.50               → Sure Thing     (iletişim kurma, zaten alacak)
Diğerleri, P(C) < 0.50               → Lost Cause     (iletişim kurma)
```

> **Not:** Sure Thing ile Lost Cause'u uplift ayıramaz — ikisinde de uplift ≈ 0.
> Fark **baz olasılıktadır**: C modelinin verdiği "teklif almadan satın alma
> olasılığı" (P(C)). Eşikler `uplift/config.py`'de; agent da `segment_customers`
> aracıyla farklı eşikler deneyebilir.

### LLM Sağlayıcıları

Agent iki backend ile çalışır; araç tanımları tek yerden (`uplift/tools.py`) her ikisine de verilir:

| Sağlayıcı | Backend | Anahtar | Varsayılan model |
|---|---|---|---|
| `anthropic` | Anthropic SDK Tool Runner | `ANTHROPIC_API_KEY` | `claude-opus-5-5` |
| `openai` | OpenAI-uyumlu | `OPENAI_API_KEY` | `gpt-5` |
| `deepseek` | OpenAI-uyumlu (`api.deepseek.com`), düşünme modu açık, `reasoning_effort: high` | `DEEPSEEK_API_KEY` | `deepseek-flash` |
| `gemini` | OpenAI-uyumlu (Google'ın OpenAI endpoint'i), düşünme seviyesi `high` | `GEMINI_API_KEY` | `gemini-4-hydrogen` |
| `custom` | OpenAI-uyumlu, adres sizden (Groq, OpenRouter, Ollama, vLLM, ...) | `LLM_API_KEY` (opsiyonel) | siz seçersiniz |

Varsayılan modeller sadece başlangıç değeridir; `--model`, `LLM_MODEL` veya Streamlit'teki model kutusuyla değiştirin.

```bash
python agent.py --provider deepseek
python agent.py --provider gemini
python agent.py --provider custom --base-url http://localhost:11434/v1 --model llama3.1
```

`--provider` verilmezse `LLM_PROVIDER`, o da yoksa anahtarı tanımlı ilk sağlayıcı seçilir.

**Limit dolarsa yedek model:** Ücretsiz kotada ana model istek limitine (HTTP 429) takılırsa yanıt aynı anahtarla yedek modelden üretilir; Gemini için varsayılan yedek `gemma-4-31b-it`. Sonraki istekler, sunucunun bildirdiği bekleme süresi (yoksa 60 sn) boyunca doğrudan yedeğe gider. Gemma modellerine araç döngüsü yerine veri özeti (segmentler, ROI, profiller, sorulan müşteri ve bütçe) tek istekle gönderilir: soru başına ~2K token, ücretsiz kotanın 16K token/dakika sınırına rahat sığar. Başka bir yedek model önce araçlarla denenir; araçları reddederse aynı veri özetine geçilir. Değiştirmek için `--fallback-model`, `LLM_FALLBACK_MODEL` veya Streamlit'teki "Yedek model" alanı; boş bırakmak yedeği kapatır.

Ayrıntılar:
- **Anthropic:** adaptive thinking, `effort: medium`, prompt caching, reddedilen isteklerde sunucu taraflı otomatik model yedeği.
- **OpenAI-uyumlu:** Chat Completions + function calling. Sağlayıcıya özel alanlar (ör. DeepSeek `reasoning_content`) geçmişte korunur. Bozuk araç argümanları modele hata olarak geri döner.
- Araçlar modele tüm tabloyu değil kısa JSON özetler döner; eksik adımları (yükle → model → segment) kendileri tamamlar.

### Streamlit Arayüzü

```bash
streamlit run app.py
```

- **Dashboard:** KPI'lar, segment dağılımı, uplift histogramı (eşik çizgileriyle), kampanya senaryoları, bütçe planına göre hedef listesi (CSV indir). LLM anahtarı gerekmez.
- **Agent:** seçilen sağlayıcıyla sohbet; araç çağrıları görünür; örnek soru butonları.
- **Müşteri:** tek müşterinin segmenti, teklifli/teklifsiz satın alma olasılığı, özellikleri.
- Kenar çubuğu: veri boyutu/seed, segment eşikleri, mesaj maliyeti, sepet, bütçe, LLM sağlayıcı/model/adres/anahtar. Arayüze girilen anahtar sadece o tarayıcı oturumunda tutulur, diske yazılmaz.

---

## Sentetik Veri

Agent'ı test etmek için gerçekçi müşteri verisi üretiyoruz:

| Özellik | Açıklama |
|---------|----------|
| age | Yaş (18-70) |
| tenure_months | Müşteri olma süresi |
| monthly_spend | Aylık harcama (TL) |
| num_products | Sahip olunan ürün sayısı |
| last_campaign_response | Son kampanyaya tepki |
| channel_preference | Tercih edilen kanal (SMS/email/push) |
| churn_risk_score | Kayıp riski skoru |
| satisfaction_score | Memnuniyet puanı |
| treatment | Önceki kampanyada teklif aldı mı? |
| converted | Satın aldı mı? |
| true_segment, true_uplift | *Gizli gerçek değerler* — sadece modelin doğruluğunu ölçmek için; modele ve Claude'a verilmez |

Gerçek segment oranları README'deki örnekle uyumlu kalibre edilmiştir (≈ %21 Persuadable, %34 Sure Thing, %38 Lost Cause, %7 Do Not Disturb).

### Sentetik Veride Ölçülen Sonuçlar (10.000 müşteri, seed=42)

| Senaryo | Hedeflenen | Maliyet | Beklenen ek dönüşüm | Net kazanç | ROI |
|---|---|---|---|---|---|
| Herkese gönder | 10.000 | 50.000 TL | 759 | 139.667 TL | 2,8x |
| Sadece Persuadable | 3.631 | 18.155 TL | 828 | 188.786 TL | 10,4x |
| 50.000 TL bütçe, uplift sıralı | 6.249 | 31.245 TL | 974 | 212.346 TL | 6,8x |

Varsayımlar: mesaj 5 TL, ortalama sepet 250 TL. "Herkese gönder" senaryosu Do Not Disturb'leri de hedeflediği için daha az ek dönüşüm getiriyor.
Segment doğruluğu (gerçek tiple eşleşme): **%60** (rastgele: %25). Bu sayılar sentetik veriye aittir; gerçek veride yeniden ölçülmelidir.

---

## Hackathon Demo Senaryosu

```
1. Terminali aç: python agent.py   (veya: streamlit run app.py → Agent sekmesi)
2. Agent başlar ve veriyi yükler
3. Kullanıcı sorar: "Bu ay kime ulaşmalıyım?"
4. Agent düşünür, tools'ları çağırır, segmentleri gösterir
5. Kullanıcı sorar: "Müşteri #4821 hakkında ne düşünüyorsun?"
6. Agent o müşteriyi açıklar: yaşı, harcaması, uplift skoru, tavsiye
7. Kullanıcı sorar: "50.000 TL bütçem var, en iyi strateji ne?"
8. Agent ROI hesaplar ve optimum listeyi çıkarır
```

---

## Rakiplerden Farkı

| Yaklaşım | Ne Ölçer | Sorun |
|----------|----------|-------|
| Geleneksel ML | Satın alma olasılığı | Zaten alacakları da hedefler |
| RFM Segmentasyon | Geçmiş davranış | Nedenselliği yok sayar |
| **Uplift Agent** | **Kampanyanın nedensel etkisi** | **Sadece değiştirebileceklerini hedefler** |

---

## Beklenen Sonuçlar

- Kampanya maliyeti: **%60-70 düşüş**
- Dönüşüm oranı: **%25-40 artış**
- Müşteri memnuniyeti: **artış** (istenmeyen mesaj azalır)
- ROI: **3x-5x iyileşme**

---

## Kurulum

```bash
git clone https://github.com/g-user-s/uplift-agent
cd uplift-agent
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# .env dosyasına kullanacağınız sağlayıcının anahtarını ekleyin
streamlit run app.py     # web arayüzü
python agent.py          # veya terminal
```

İsteğe bağlı:

```bash
python -m uplift.data_generator -n 20000 --seed 1   # farklı veri üret (data/customers.csv)
pip install -r requirements-dev.txt && pytest       # testler (API anahtarı gerekmez)
```

---

*LLM agent + Causal Machine Learning*
