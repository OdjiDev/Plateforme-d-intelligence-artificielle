from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.ml.sentiment import DEFAULT_ARTIFACT_PATH


def _client(tmp_path: Path) -> TestClient:
    settings = Settings(
        _env_file=None,
        app_env="test",
        database_url=f"sqlite:///{tmp_path / 'lifecycle.db'}",
        artifacts_dir=tmp_path / "artifacts",
        upload_dir=tmp_path / "uploads",
        auto_bootstrap=True,
    )
    return TestClient(create_app(settings))


def _register(client: TestClient, **overrides):
    payload = {
        "name": "sentiment-fr",
        "version": "2.0.0",
        "task": "text-classification",
        "provider": "scikit-learn",
        "description": "Version candidate",
        "artifact_path": DEFAULT_ARTIFACT_PATH,
    }
    payload.update(overrides)
    response = client.post("/api/v1/models", json=payload)
    assert response.status_code == 201, response.text
    return response.json()


def test_activation_archives_previous_version(tmp_path):
    with _client(tmp_path) as client:
        models = client.get("/api/v1/models").json()["items"]
        previous = models[0]
        candidate = _register(client)

        response = client.post(f"/api/v1/models/{candidate['id']}/activate")
        assert response.status_code == 200
        assert response.json()["status"] == "active"
        assert response.json()["is_loaded"] is True

        old = client.get(f"/api/v1/models/{previous['id']}").json()
        assert old["status"] == "archived"
        assert old["is_loaded"] is False


def test_activation_without_artifact_returns_503_and_keeps_state(tmp_path):
    with _client(tmp_path) as client:
        active = client.get("/api/v1/models").json()["items"][0]
        candidate = _register(client, artifact_path=None)

        response = client.post(f"/api/v1/models/{candidate['id']}/activate")
        assert response.status_code == 503
        assert client.get(f"/api/v1/models/{active['id']}").json()["status"] == "active"
        assert client.get(f"/api/v1/models/{candidate['id']}").json()["status"] == "registered"


def test_unload_is_idempotent(tmp_path):
    with _client(tmp_path) as client:
        model = client.get("/api/v1/models").json()["items"][0]
        first = client.post(f"/api/v1/models/{model['id']}/unload")
        second = client.post(f"/api/v1/models/{model['id']}/unload")
        assert first.status_code == 200
        assert first.json()["is_loaded"] is False
        assert second.status_code == 200
        assert second.json()["status"] == "active"


def test_delete_inactive_candidate(tmp_path):
    with _client(tmp_path) as client:
        candidate = _register(client)
        response = client.delete(f"/api/v1/models/{candidate['id']}")
        assert response.status_code == 204
