import pytest
from fastapi.testclient import TestClient

from rsr.serving.api import create_app


@pytest.fixture(scope="module")
def client(settings, container):
    with TestClient(create_app(settings, container)) as c:
        yield c


def test_health_and_ready(client):
    assert client.get("/healthz").json() == {"status": "ok"}
    ready = client.get("/readyz").json()
    assert ready["status"] == "ready" and ready["llm_provider"] == "fake"


def test_recommend_warm_user_with_intent(client, warm_user):
    r = client.post("/recommend", json={"user_id": warm_user, "intent": "something light for a Friday night", "k": 5})
    assert r.status_code == 200
    body = r.json()
    assert len(body["items"]) == 5 and body["cold_start"] is False
    assert body["llm"]["status"] in {"used", "partial"}
    assert {"retrieval", "ranking", "llm_rerank", "total"} <= set(body["stage_ms"])
    assert body["items"][0]["reason"]


def test_recommend_cold_user_without_llm(client):
    r = client.post("/recommend", json={"user_id": 123456789, "k": 3, "use_llm": False})
    body = r.json()
    assert r.status_code == 200 and body["cold_start"] is True and len(body["items"]) == 3
    assert body["llm"]["status"] == "disabled"


def test_input_validation(client):
    assert client.post("/recommend", json={"k": 500}).status_code == 422
    assert client.post("/recommend", json={"k": 0}).status_code == 422
    assert client.post("/recommend", json={"intent": "x" * 301}).status_code == 422


def test_metrics_expose_stage_latency(client, warm_user):
    client.post("/recommend", json={"user_id": warm_user})
    text = client.get("/metrics").text
    assert "rsr_stage_seconds_bucket" in text and "rsr_llm_rerank_total" in text
