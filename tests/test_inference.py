from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app


def test_predict_returns_label_and_probabilities(bootstrapped_client: TestClient):
    response = bootstrapped_client.post(
        "/api/v1/inference/predict",
        json={
            "model": "sentiment-fr",
            "inputs": [
                "J'adore ce service, il est excellent.",
                "Je déteste ce produit, il est catastrophique.",
            ],
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["model"]["name"] == "sentiment-fr"
    assert payload["model"]["version"] == "1.0.0"
    assert payload["batch_size"] == 2
    assert payload["latency_ms"] >= 0
    assert [item["label"] for item in payload["predictions"]] == ["positive", "negative"]
    assert all(item["score"] >= 0.5 for item in payload["predictions"])
    assert set(payload["predictions"][0]["scores"]) == {"negative", "positive"}


def test_predict_by_id_and_explicit_version(bootstrapped_client: TestClient):
    model = bootstrapped_client.get("/api/v1/models").json()["items"][0]

    by_id = bootstrapped_client.post(
        "/api/v1/inference/predict",
        json={"model": model["id"], "inputs": ["Une expérience parfaite."]},
    )
    assert by_id.status_code == 200

    by_version = bootstrapped_client.post(
        "/api/v1/inference/predict",
        json={
            "model": "sentiment-fr",
            "version": "1.0.0",
            "inputs": ["Une expérience parfaite."],
        },
    )
    assert by_version.status_code == 200


def test_predict_lazily_reloads_unloaded_model(bootstrapped_client: TestClient):
    model = bootstrapped_client.get("/api/v1/models").json()["items"][0]
    assert bootstrapped_client.post(f"/api/v1/models/{model['id']}/unload").status_code == 200

    response = bootstrapped_client.post(
        "/api/v1/inference/predict",
        json={"model": "sentiment-fr", "inputs": ["Service impeccable."]},
    )
    assert response.status_code == 200
    assert bootstrapped_client.get(f"/api/v1/models/{model['id']}").json()["is_loaded"] is True


def test_unknown_model_returns_404(bootstrapped_client: TestClient):
    response = bootstrapped_client.post(
        "/api/v1/inference/predict",
        json={"model": "unknown-model", "inputs": ["Bonjour"]},
    )
    assert response.status_code == 404


def test_register_model_without_artifact_cannot_predict(bootstrapped_client: TestClient):
    registered = bootstrapped_client.post(
        "/api/v1/models",
        json={
            "name": "candidate",
            "version": "0.1.0",
            "artifact_path": None,
        },
    ).json()
    response = bootstrapped_client.post(
        "/api/v1/inference/predict",
        json={"model": registered["id"], "inputs": ["Bonjour"]},
    )
    assert response.status_code == 503
    assert "artefact" in response.json()["detail"].lower()


def test_archived_model_cannot_be_used_directly(bootstrapped_client: TestClient):
    previous = bootstrapped_client.get("/api/v1/models").json()["items"][0]
    candidate = bootstrapped_client.post(
        "/api/v1/models",
        json={
            "name": "sentiment-fr",
            "version": "2.0.0",
            "artifact_path": previous["artifact_path"],
        },
    ).json()
    assert bootstrapped_client.post(f"/api/v1/models/{candidate['id']}/activate").status_code == 200

    response = bootstrapped_client.post(
        "/api/v1/inference/predict",
        json={
            "model": "sentiment-fr",
            "version": "1.0.0",
            "inputs": ["Bonjour"],
        },
    )
    assert response.status_code == 409
    assert "archivé" in response.json()["detail"]


def test_batch_size_limit(tmp_path: Path):
    settings = Settings(
        _env_file=None,
        app_env="test",
        database_url=f"sqlite:///{tmp_path / 'limit.db'}",
        artifacts_dir=tmp_path / "artifacts",
        upload_dir=tmp_path / "uploads",
        auto_bootstrap=True,
        max_batch_size=2,
    )
    with TestClient(create_app(settings)) as client:
        response = client.post(
            "/api/v1/inference/predict",
            json={"model": "sentiment-fr", "inputs": ["a", "b", "c"]},
        )
    assert response.status_code == 422
    assert "taille maximale" in response.json()["detail"]


@pytest.mark.parametrize(
    "inputs",
    [[], [""], ["   "], ["x" * 5001]],
)
def test_invalid_inputs_are_rejected(bootstrapped_client: TestClient, inputs):
    response = bootstrapped_client.post(
        "/api/v1/inference/predict",
        json={"model": "sentiment-fr", "inputs": inputs},
    )
    assert response.status_code == 422
