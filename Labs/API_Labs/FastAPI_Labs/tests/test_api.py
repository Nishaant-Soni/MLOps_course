"""
API tests. Run from the lab root:  pytest -v
They train a fresh model into a temp directory, so they don't touch model/.
"""
import copy

import pytest
from fastapi.testclient import TestClient

import config
from schemas import EXAMPLE_WINE

HEADERS = {"X-API-Key": config.API_KEY}


@pytest.fixture(scope="session")
def model_path(tmp_path_factory):
    import train
    from data import load_data, split_data

    path = tmp_path_factory.mktemp("model") / "wine_model.pkl"
    original = train.MODEL_PATH
    train.MODEL_PATH = path
    try:
        train.fit_model(*_reorder(split_data(*load_data())))
    finally:
        train.MODEL_PATH = original
    return path


def _reorder(split):
    X_train, X_test, y_train, y_test = split
    return X_train, y_train, X_test, y_test


@pytest.fixture
def client(model_path, monkeypatch):
    monkeypatch.setattr(config, "MODEL_PATH", model_path)
    from main import app

    with TestClient(app) as c:  # `with` triggers the lifespan (model load)
        yield c


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["model_loaded"] is True


def test_health_503_when_model_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODEL_PATH", tmp_path / "missing.pkl")
    from main import app

    with TestClient(app) as c:
        assert c.get("/health").status_code == 503
        assert c.post("/predict", json=EXAMPLE_WINE).status_code == 503


def test_predict_single(client):
    r = client.post("/predict", json=EXAMPLE_WINE)
    assert r.status_code == 200
    body = r.json()
    assert body["cultivar"] == "cultivar_1"
    assert body["label"] == 0
    assert abs(sum(body["probabilities"].values()) - 1) < 1e-3
    assert body["warnings"] == []
    assert "X-Request-ID" in r.headers and "X-Process-Time-Ms" in r.headers


def test_predict_rejects_negative_value(client):
    bad = {**EXAMPLE_WINE, "alcohol": -1}
    assert client.post("/predict", json=bad).status_code == 422


def test_predict_rejects_missing_and_extra_fields(client):
    missing = {k: v for k, v in EXAMPLE_WINE.items() if k != "proline"}
    assert client.post("/predict", json=missing).status_code == 422
    extra = {**EXAMPLE_WINE, "colour": "red"}
    assert client.post("/predict", json=extra).status_code == 422


def test_out_of_range_warning(client):
    sample = {**EXAMPLE_WINE, "proline": 2400}  # valid input but far beyond training max
    r = client.post("/predict", json=sample)
    assert r.status_code == 200
    assert any("proline" in w for w in r.json()["warnings"])


def test_batch(client):
    samples = [EXAMPLE_WINE, copy.deepcopy(EXAMPLE_WINE)]
    r = client.post("/predict/batch", json={"samples": samples})
    assert r.status_code == 200
    assert r.json()["count"] == 2


def test_batch_limits(client):
    assert client.post("/predict/batch", json={"samples": []}).status_code == 422
    too_many = [EXAMPLE_WINE] * (config.MAX_BATCH_SIZE + 1)
    assert client.post("/predict/batch", json={"samples": too_many}).status_code == 422


def test_model_info(client):
    body = client.get("/model/info").json()
    assert body["metrics"]["test_accuracy"] > 0.9
    assert len(body["feature_names"]) == 13


def test_reload_requires_api_key(client):
    assert client.post("/model/reload").status_code == 401
    assert client.post("/model/reload", headers={"X-API-Key": "wrong"}).status_code == 401
    # non-ASCII key must be rejected with 401, not crash with 500
    non_ascii = {"X-API-Key": "café".encode("latin-1")}
    assert client.post("/model/reload", headers=non_ascii).status_code == 401
    r = client.post("/model/reload", headers=HEADERS)
    assert r.status_code == 200
    assert r.json()["status"] == "reloaded"
