from fastapi.testclient import TestClient
from sqlalchemy import select

from app.models import AIModel


def _create_payload(**overrides):
    payload = {
        "name": "custom-classifier",
        "version": "1.0.0",
        "task": "text-classification",
        "provider": "custom",
        "description": "Un modèle de démonstration.",
        "config": {"language": "fr"},
    }
    payload.update(overrides)
    return payload


def test_register_and_get_model(client: TestClient):
    response = client.post("/api/v1/models", json=_create_payload())
    assert response.status_code == 201
    model = response.json()
    assert model["status"] == "registered"
    assert model["is_loaded"] is False
    assert model["config"] == {"language": "fr"}

    detail = client.get(f"/api/v1/models/{model['id']}")
    assert detail.status_code == 200
    assert detail.json()["name"] == "custom-classifier"


def test_duplicate_model_returns_conflict(client: TestClient):
    assert client.post("/api/v1/models", json=_create_payload()).status_code == 201
    response = client.post("/api/v1/models", json=_create_payload())
    assert response.status_code == 409
    assert "existe déjà" in response.json()["detail"]


def test_list_filter_and_pagination(client: TestClient):
    for index in range(3):
        response = client.post(
            "/api/v1/models",
            json=_create_payload(name=f"classifier-{index}", version="1.0.0"),
        )
        assert response.status_code == 201

    response = client.get("/api/v1/models", params={"limit": 2, "offset": 0})
    assert response.status_code == 200
    payload = response.json()
    assert payload["total"] == 3
    assert len(payload["items"]) == 2
    assert payload["limit"] == 2

    filtered = client.get(
        "/api/v1/models",
        params={"task": "text-classification", "name": "classifier-1"},
    )
    assert filtered.status_code == 200
    assert filtered.json()["total"] == 1


def test_update_model_metadata(client: TestClient):
    model = client.post("/api/v1/models", json=_create_payload()).json()
    response = client.patch(
        f"/api/v1/models/{model['id']}",
        json={"description": "Description actualisée", "config": {"language": "en"}},
    )
    assert response.status_code == 200
    assert response.json()["description"] == "Description actualisée"
    assert response.json()["config"] == {"language": "en"}


def test_delete_registered_model(client: TestClient):
    model = client.post("/api/v1/models", json=_create_payload()).json()
    response = client.delete(f"/api/v1/models/{model['id']}")
    assert response.status_code == 204
    assert client.get(f"/api/v1/models/{model['id']}").status_code == 404


def test_active_model_cannot_be_deleted(client: TestClient, app):
    with app.state.session_factory() as db:
        model = AIModel(name="production-model", version="1.0.0", status="active")
        db.add(model)
        db.commit()
        model_id = model.id

    response = client.delete(f"/api/v1/models/{model_id}")
    assert response.status_code == 409

    with app.state.session_factory() as db:
        assert db.scalar(select(AIModel).where(AIModel.id == model_id)) is not None


def test_not_found_and_validation_errors(client: TestClient):
    assert client.get("/api/v1/models/inconnu").status_code == 404
    invalid = client.post("/api/v1/models", json=_create_payload(name="Nom Invalide"))
    assert invalid.status_code == 422


def test_invalid_filters_return_422(client: TestClient):
    assert client.get("/api/v1/models", params={"status": "inconnu"}).status_code == 422
    assert client.get("/api/v1/models", params={"limit": 0}).status_code == 422
