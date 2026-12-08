"""FastAPI contract tests; no model checkpoint or microphone required."""

from fastapi.testclient import TestClient

from src import web_demo


client = TestClient(web_demo.app)


def test_health_endpoint_reports_checkpoint_readiness():
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is web_demo.CHECKPOINT_PATH.exists()
    assert body["device"] in ("cpu", "cuda")


def test_prediction_rejects_unsupported_content_type():
    response = client.post("/api/predict", content=b"sound", headers={"content-type": "text/plain"})
    assert response.status_code == 415


def test_prediction_rejects_empty_audio():
    response = client.post("/api/predict", content=b"", headers={"content-type": "audio/wav"})
    assert response.status_code == 400
    assert response.json()["detail"] == "Empty audio body."


def test_prediction_route_forwards_wav_and_returns_response(monkeypatch):
    received = []

    def fake_prediction(data):
        received.append(data)
        return {"label": "positive", "positive_probability": 0.75}

    monkeypatch.setattr(web_demo, "predict_wav_bytes", fake_prediction)
    response = client.post("/api/predict", content=b"fake-wave", headers={"content-type": "audio/wav"})
    assert response.status_code == 200
    assert response.json()["label"] == "positive"
    assert received == [b"fake-wave"]
