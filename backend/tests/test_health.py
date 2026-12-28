from fastapi.testclient import TestClient


def test_health_endpoint_reports_ok(client: TestClient, require_ffmpeg: None) -> None:
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["database_ready"] is True
    assert payload["storage_ready"] is True
    assert payload["ffmpeg_available"] is True
    assert payload["ffprobe_available"] is True
    assert payload["ffmpeg_version"]
    assert payload["ffprobe_version"]
