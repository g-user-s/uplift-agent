import json

from uplift import tools


def call(tool, **kwargs):
    return json.loads(tool(**kwargs))


def test_tools_auto_run_missing_steps(data_file):
    # Veri yüklenmeden ROI istenirse yükle → model → segment zinciri çalışır.
    r = call(tools.calculate_roi, budget_tl=5000)
    assert len(r["senaryolar"]) == 3
    assert "segment" in tools.get_state().df.columns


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


def test_load_keeps_existing_data(data_file):
    from uplift.data_generator import generate

    tools.set_dataframe(generate(n=500, seed=3), "ui")
    assert call(tools.load_customers)["musteri_sayisi"] == 500  # dosyadan yeniden yüklemez


def test_state_is_per_context(data_file):
    import contextvars

    call(tools.load_customers)

    def other():
        tools.use_state(tools.AgentState())
        return tools.get_state().df

    assert contextvars.copy_context().run(other) is None
    assert tools.get_state().df is not None


def test_call_tool_errors_are_json():
    assert json.loads(tools.call_tool("yok", {}))["hata"]
    assert "hata" in json.loads(tools.call_tool("explain_customer", {"customer_id": "abc"}))


def test_parse_question():
    assert tools.parse_question("Müşteri #4821 hakkında?") == ([4821], None)
    assert tools.parse_question("50.000 TL bütçem var") == ([], 50000.0)
    assert tools.parse_question("50 bin TL ile müşteri 12") == ([12], 50000.0)
    assert tools.parse_question("merhaba") == ([], None)


def test_context_snapshot_keeps_current_thresholds(data_file):
    call(tools.segment_customers, persuadable_uplift=0.3)
    snap = tools.context_snapshot("müşteri 5 için 10.000 TL")
    assert snap["segmentasyon"]["esikler"]["persuadable_uplift"] == 0.3
    assert snap["sorulan_musteriler"][0]["customer_id"] == 5
    assert len(snap["roi"]["senaryolar"]) == 3
