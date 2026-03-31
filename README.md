# Uplift Agent — Akıllı Müşteri İletişim Motoru

> "Herkese ulaşmak değil, doğru kişiye ulaşmak."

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
│                  (Claude AI Beyni)                  │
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
uplift/
├── agent.py          # Ana agent — Claude ile konuşur, tools'u çağırır
├── tools.py          # 6 araç: veri, model, segment, ROI, strateji, açıklama
├── model.py          # Uplift modeli (T-Learner: iki ayrı ML modeli)
├── data_generator.py # Gerçekçi sentetik müşteri verisi üretici
├── requirements.txt  # anthropic, scikit-learn, pandas, numpy
└── .env.example      # ANTHROPIC_API_KEY
```

### Uplift Modeli: T-Learner

İki ayrı model eğitilir:
- **T model**: Teklif alan müşterilerin satın alma olasılığı
- **C model**: Teklif almayan müşterilerin satın alma olasılığı
- **Uplift skoru** = T(müşteri) - C(müşteri)

```
Uplift > +0.10  → Persuadable  (iletişim kur)
Uplift > +0.03  → Sure Thing   (iletişim kurma)
Uplift < -0.05  → Do Not Disturb (kesinlikle kurma)
Diğerleri       → Lost Cause   (iletişim kurma)
```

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

---

## Hackathon Demo Senaryosu

```
1. Terminali aç: python agent.py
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
# .env dosyasına ANTHROPIC_API_KEY ekle
python agent.py
```

---

*Powered by Claude AI + Causal Machine Learning*
