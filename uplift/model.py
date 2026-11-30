"""T-Learner uplift modeli.

İki ayrı sınıflandırıcı eğitilir:
- T modeli: teklif alan müşterilerde satın alma olasılığı
- C modeli: teklif almayan müşterilerde satın alma olasılığı
Uplift = P(T) - P(C)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split

from .config import FEATURES


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """Model girdisi: sayısal özellikler + kanal tercihi one-hot."""
    X = df[FEATURES].copy()
    for ch in ("SMS", "email", "push"):
        X[f"channel_{ch}"] = (X["channel_preference"] == ch).astype(int)
    return X.drop(columns=["channel_preference"])


def qini_coefficient(uplift: np.ndarray, treatment: np.ndarray, outcome: np.ndarray) -> float:
    """Normalize edilmemiş Qini katsayısı: model eğrisi ile rastgele hedefleme arasındaki alan.

    Pozitif değer → model, kampanyadan etkilenenleri rastgeleden iyi sıralıyor.
    """
    order = np.argsort(-uplift)
    t = treatment[order]
    y = outcome[order]
    cum_t = np.cumsum(t)
    cum_c = np.cumsum(1 - t)
    cum_yt = np.cumsum(y * t)
    cum_yc = np.cumsum(y * (1 - t))
    with np.errstate(divide="ignore", invalid="ignore"):
        qini = cum_yt - np.where(cum_c > 0, cum_yc * cum_t / cum_c, 0.0)
    n = len(uplift)
    random_line = np.linspace(0, qini[-1], n)
    return float(np.mean(qini - random_line) / n)


@dataclass
class TLearner:
    random_state: int = 42
    model_t: GradientBoostingClassifier = field(init=False)
    model_c: GradientBoostingClassifier = field(init=False)
    feature_importance_: pd.Series | None = field(init=False, default=None)
    metrics_: dict = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        params = dict(
            n_estimators=300, max_depth=2, learning_rate=0.05, min_samples_leaf=100, subsample=0.8,
            random_state=self.random_state,
        )
        self.model_t = GradientBoostingClassifier(**params)
        self.model_c = GradientBoostingClassifier(**params)

    def fit(self, df: pd.DataFrame, test_size: float = 0.3) -> "TLearner":
        train, test = train_test_split(
            df, test_size=test_size, random_state=self.random_state, stratify=df["treatment"]
        )
        self._fit(train)
        pred = self.predict(test)
        self.metrics_ = {
            "train_size": len(train),
            "test_size": len(test),
            "qini_test": round(
                qini_coefficient(pred["uplift"].to_numpy(), test["treatment"].to_numpy(), test["converted"].to_numpy()),
                4,
            ),
        }
        # Son model tüm veriyle eğitilir.
        self._fit(df)
        return self

    def _fit(self, df: pd.DataFrame) -> None:
        X = encode_features(df)
        t = df["treatment"] == 1
        self.model_t.fit(X[t], df.loc[t, "converted"])
        self.model_c.fit(X[~t], df.loc[~t, "converted"])
        imp = (self.model_t.feature_importances_ + self.model_c.feature_importances_) / 2
        self.feature_importance_ = pd.Series(imp, index=X.columns).sort_values(ascending=False)

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        X = encode_features(df)
        p_t = self.model_t.predict_proba(X)[:, 1]
        p_c = self.model_c.predict_proba(X)[:, 1]
        return pd.DataFrame({"p_treat": p_t, "p_control": p_c, "uplift": p_t - p_c}, index=df.index)
