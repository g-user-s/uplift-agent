import numpy as np
import pandas as pd
import pytest

from uplift import config
from uplift.model import qini_coefficient
from uplift.roi import compare_scenarios
from uplift.segments import assign_segments


def test_generator_shape_and_mix(df):
    expected = {"customer_id", "treatment", "converted", "true_segment", *config.FEATURES}
    assert expected <= set(df.columns)
    assert df["customer_id"].is_unique
    mix = df["true_segment"].value_counts(normalize=True)
    for seg, target in {"Persuadable": 0.21, "Sure Thing": 0.34, "Lost Cause": 0.38, "Do Not Disturb": 0.07}.items():
        assert abs(mix[seg] - target) < 0.05
    assert 0.4 < df["treatment"].mean() < 0.6


def test_model_learns_uplift(scored):
    assert scored[["uplift", "true_uplift"]].corr().iloc[0, 1] > 0.4
    acc = (scored["segment"] == scored["true_segment"]).mean()
    assert acc > 0.45  # rastgele ≈ 0.25
    persuadable_recall = (scored.loc[scored.true_segment == "Persuadable", "segment"] == "Persuadable").mean()
    assert persuadable_recall > 0.6


def test_qini_positive_for_true_uplift_and_beats_random(df):
    t, y = df["treatment"].to_numpy(), df["converted"].to_numpy()
    good = qini_coefficient(df["true_uplift"].to_numpy(), t, y)
    rand = qini_coefficient(np.random.default_rng(0).random(len(df)), t, y)
    assert good > 0 and good > rand


@pytest.mark.parametrize(
    "uplift,p_control,expected",
    [
        (0.20, 0.10, "Persuadable"),
        (0.10, 0.90, "Persuadable"),
        (-0.05, 0.60, "Do Not Disturb"),
        (0.02, 0.80, "Sure Thing"),
        (0.02, 0.05, "Lost Cause"),
        (-0.01, 0.50, "Sure Thing"),
    ],
)
def test_segment_rules(uplift, p_control, expected):
    scores = pd.DataFrame({"uplift": [uplift], "p_control": [p_control]})
    assert assign_segments(scores).iloc[0] == expected


def test_roi_arithmetic():
    scored = pd.DataFrame({
        "customer_id": [1, 2, 3, 4],
        "uplift": [0.5, 0.2, 0.01, -0.1],
        "segment": ["Persuadable", "Persuadable", "Lost Cause", "Do Not Disturb"],
    })
    r = compare_scenarios(scored, budget_tl=10, cost_per_message=5, order_value=100)
    everyone, smart, budget = r["senaryolar"]
    assert everyone["maliyet_tl"] == 20 and everyone["beklenen_ek_gelir_tl"] == pytest.approx(61.0)
    assert smart["hedeflenen_musteri"] == 2 and smart["net_kazanc_tl"] == pytest.approx(60.0)
    assert r["tasarruf_tl"] == 10 and r["maliyet_dususu_yuzde"] == 50.0
    # Bütçe 2 mesaj; yalnızca uplift*100 > 5 olanlar → 1 ve 2
    assert budget["hedeflenen_musteri"] == 2
    assert r["butce_listesi_customer_ids_ilk20"] == [1, 2]
