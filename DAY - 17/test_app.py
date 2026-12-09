import importlib

import pytest

import train_model

GOOD = [0.038, 0.050, 0.061, 0.022, -0.044, -0.034, -0.043, -0.002, 0.019, -0.017]


@pytest.fixture()
def client(tmp_path, monkeypatch):
    train_model.run(registry_dir=str(tmp_path / "reg"))
    monkeypatch.setenv("REGISTRY_DIR", str(tmp_path / "reg"))
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    import app as app_module
    app_module = importlib.reload(app_module)  # fresh metrics + model per test
    yield app_module.app.test_client(), tmp_path
    for h in list(app_module.logger.handlers):
        h.close()
        app_module.logger.removeHandler(h)


def test_health_starts_empty(client):
    c, _ = client
    body = c.get("/health").get_json()
    assert body["status"] == "ok"
    assert body["error_count"] == 0
    assert body["avg_latency_ms"] is None


def test_predict_updates_health_and_metrics(client):
    c, _ = client
    for _ in range(3):
        assert c.post("/predict", json={"features": GOOD}).status_code == 200
    health = c.get("/health").get_json()
    assert health["total_predictions"] == 3
    assert health["avg_latency_ms"] > 0
    text = c.get("/metrics").get_data(as_text=True)
    assert "ml_api_predictions_total 3" in text
    assert c.get("/metrics?format=json").get_json()["total_predictions"] == 3


def test_errors_are_counted(client):
    c, _ = client
    assert c.post("/predict", json={"features": [1, 2]}).status_code == 400
    assert c.post("/predict", data="nope").status_code == 400
    assert c.post("/predict", json={"features": GOOD}).status_code == 200
    assert c.get("/health").get_json()["error_count"] == 2
    assert "ml_api_errors_total 2" in c.get("/metrics").get_data(as_text=True)


def test_requests_are_logged_to_file(client):
    c, tmp = client
    c.post("/predict", json={"features": GOOD})
    log = (tmp / "logs" / "api.log").read_text()
    assert "POST /predict -> 200" in log
    assert "run_prediction took" in log
