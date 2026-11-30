"""Gerçekçi sentetik müşteri verisi üretir.

Her müşteriye gizli bir gerçek tip (`true_segment`) atanır. Satın alma
olasılığı bu tipe göre teklif alındığında / alınmadığında farklıdır; böylece
modelin bulduğu segmentler gerçekle karşılaştırılabilir.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DEFAULT_DATA_PATH

CHANNELS = ["SMS", "email", "push"]

# (p_control, p_treatment) — gerçek tipe göre temel olasılıklar
_TYPE_PROBS = {
    "Persuadable": (0.08, 0.55),
    "Sure Thing": (0.80, 0.82),
    "Lost Cause": (0.03, 0.04),
    "Do Not Disturb": (0.55, 0.15),
}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate(n: int = 10_000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    age = rng.integers(18, 71, n)
    tenure = rng.integers(1, 121, n)
    monthly_spend = np.round(rng.gamma(2.0, 400.0, n), 2)
    num_products = rng.integers(1, 7, n)
    last_resp = rng.binomial(1, 0.3, n)
    channel = rng.choice(CHANNELS, n, p=[0.4, 0.35, 0.25])
    churn = np.round(rng.beta(2, 5, n), 3)
    satisfaction = rng.integers(1, 11, n)

    # Gerçek tipi özelliklere bağla ki model öğrenebilsin.
    z_age = (age - 44) / 15
    z_ten = (tenure - 60) / 35
    z_spend = (monthly_spend - 800) / 560
    z_sat = (satisfaction - 5.5) / 2.9
    z_churn = (churn - 0.29) / 0.16

    logits = np.column_stack([
        # Persuadable: orta yaş, kampanyaya önceden tepki vermiş, orta-yüksek churn
        0.9 * last_resp + 0.6 * z_churn - 0.5 * np.abs(z_age) + 0.30,
        # Sure Thing: uzun süreli, memnun, çok ürünlü, yüksek harcama
        0.9 * z_ten + 0.8 * z_sat + 0.5 * z_spend + 0.3 * (num_products - 3.5) - 0.06,
        # Lost Cause: düşük harcama, düşük memnuniyet, yeni müşteri
        -0.8 * z_spend - 0.6 * z_sat - 0.5 * z_ten + 0.16,
        # Do Not Disturb: yaşlı, memnuniyeti düşük, push tercih eden
        0.7 * z_age - 0.5 * z_sat + 0.8 * (channel == "push") - 0.88,
    ])
    # Sıcaklık: tipleri özelliklerden öğrenilebilir kılar; sabitler oranları
    # README'deki ≈ %21 / %34 / %38 / %7 dağılımına kalibre eder.
    logits = 3.0 * logits
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    types = np.array(list(_TYPE_PROBS))
    u = rng.random(n)
    idx = np.minimum((probs.cumsum(axis=1) < u[:, None]).sum(axis=1), 3)
    true_segment = types[idx]

    p_c = np.array([_TYPE_PROBS[t][0] for t in true_segment])
    p_t = np.array([_TYPE_PROBS[t][1] for t in true_segment])
    # Küçük bireysel gürültü
    noise = rng.normal(0, 0.03, n)
    p_c = np.clip(p_c + noise, 0.001, 0.999)
    p_t = np.clip(p_t + noise, 0.001, 0.999)

    treatment = rng.binomial(1, 0.5, n)
    converted = rng.binomial(1, np.where(treatment == 1, p_t, p_c))

    return pd.DataFrame({
        "customer_id": np.arange(1, n + 1),
        "age": age,
        "tenure_months": tenure,
        "monthly_spend": monthly_spend,
        "num_products": num_products,
        "last_campaign_response": last_resp,
        "channel_preference": channel,
        "churn_risk_score": churn,
        "satisfaction_score": satisfaction,
        "treatment": treatment,
        "converted": converted,
        "true_segment": true_segment,
        "true_uplift": np.round(p_t - p_c, 4),
    })


def main() -> None:
    parser = argparse.ArgumentParser(description="Sentetik müşteri verisi üret")
    parser.add_argument("-n", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("-o", "--out", type=Path, default=DEFAULT_DATA_PATH)
    args = parser.parse_args()

    df = generate(args.n, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"{len(df)} müşteri → {args.out}")
    print(df["true_segment"].value_counts(normalize=True).round(3).to_string())


if __name__ == "__main__":
    main()
