import json

from uplift import tools


def call(tool, **kwargs):
    return json.loads(tool(**kwargs))


def test_tools_auto_run_missing_steps(data_file):
    # Veri yüklenmeden ROI istenirse yükle → model → segment zinciri çalışır.
    r = call(tools.calculate_roi, budget_tl=5000)
    assert len(r["senaryolar"]) == 3
    assert "segment" in tools.STATE.df.columns


def test_full_flow(data_file):
    loaded = call(tools.load_customers)
    assert loaded["musteri_sayisi"] == 3000
    assert "true_segment" not in loaded["kolonlar"]

    model = call(tools.run_uplift_model)
    assert model["qini_test"] > 0

    seg = call(tools.segment_customers)
    assert sum(s["adet"] for s in seg["segmentler"].values()) == 3000

    strat = call(tools.generate_strategy, segment="Persuadable")
    assert set(strat["segment_profilleri"]) == {"Persuadable"}
    assert "hata" in call(tools.generate_strategy, segment="Yok")

    cust = call(tools.explain_customer, customer_id=42)
    assert cust["segment"] in {"Persuadable", "Sure Thing", "Lost Cause", "Do Not Disturb"}
    assert abs(cust["uplift"] - (cust["p_teklif_alirsa"] - cust["p_teklif_almazsa"])) < 1e-3
    assert "hata" in call(tools.explain_customer, customer_id=999999)


def test_custom_thresholds(data_file):
    strict = call(tools.segment_customers, persuadable_uplift=0.3)
    loose = call(tools.segment_customers, persuadable_uplift=0.05)
    assert strict["segmentler"]["Persuadable"]["adet"] < loose["segmentler"]["Persuadable"]["adet"]


def test_tool_schemas():
    names = {t.to_dict()["name"] for t in tools.ALL_TOOLS}
    assert names == {
        "load_customers", "run_uplift_model", "segment_customers",
        "calculate_roi", "generate_strategy", "explain_customer",
    }
