import pytest

from uplift.data_generator import generate
from uplift.model import TLearner
from uplift.segments import assign_segments


@pytest.fixture(scope="session")
def df():
    return generate(n=6000, seed=7)


@pytest.fixture(scope="session")
def scored(df):
    model = TLearner().fit(df)
    out = df.join(model.predict(df))
    out["segment"] = assign_segments(out)
    return out


@pytest.fixture
def data_file(tmp_path, monkeypatch):
    """Araçları geçici bir veri dosyasıyla çalıştırır."""
    from uplift import config, tools

    path = tmp_path / "customers.csv"
    generate(n=3000, seed=1).to_csv(path, index=False)
    monkeypatch.setattr(config, "DEFAULT_DATA_PATH", path)
    tools.get_state().reset()
    yield path
    tools.get_state().reset()
