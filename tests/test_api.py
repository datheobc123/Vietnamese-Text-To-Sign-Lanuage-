"""FastAPI endpoint integration tests."""

from fastapi.testclient import TestClient

from app.server import app


def test_health_and_translate_out_of_the_box():
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        payload = health.json()
        assert payload["pipeline_ready"] is True

        home = client.get("/")
        assert home.status_code == 200

        resp = client.post("/translate", data={"text": "Chào bạn", "search_mode": "greedy"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["success"] is True
        assert body["video_url"].startswith("/results/")
        assert len(body["matched_tokens"]) == 2
