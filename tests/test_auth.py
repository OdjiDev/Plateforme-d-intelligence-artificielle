from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app

HEADERS = {"X-API-Key": "secret-demo"}


@pytest.fixture
def secured_client(tmp_path: Path) -> Iterator[TestClient]:
    settings = Settings(
        _env_file=None,
        app_env="test",
        database_url=f"sqlite:///{tmp_path / 'secured.db'}",
        artifacts_dir=tmp_path / "artifacts",
        upload_dir=tmp_path / "uploads",
        auto_bootstrap=False,
        api_key="secret-demo",
    )
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def test_health_and_root_stay_public(secured_client: TestClient):
    assert secured_client.get("/api/v1/health").status_code == 200
    assert secured_client.get("/api/v1/health/ready").status_code == 200
    assert secured_client.get("/").status_code == 200


def test_web_ui_stays_public(secured_client: TestClient):
    assert secured_client.get("/ui/").status_code == 200
    assert secured_client.get("/ui/app.js").status_code == 200


def test_business_routes_require_api_key(secured_client: TestClient):
    response = secured_client.get("/api/v1/models")
    assert response.status_code == 401
    assert response.json()["detail"] == "Clé d'API manquante ou invalide."
    assert response.headers["WWW-Authenticate"] == "ApiKey"


def test_wrong_api_key_is_rejected(secured_client: TestClient):
    response = secured_client.get("/api/v1/models", headers={"X-API-Key": "mauvaise-cle"})
    assert response.status_code == 401


def test_valid_api_key_unlocks_every_route(secured_client: TestClient):
    assert secured_client.get("/api/v1/models", headers=HEADERS).status_code == 200
    assert secured_client.get("/api/v1/documents", headers=HEADERS).status_code == 200
    assert secured_client.get("/api/v1/conversations", headers=HEADERS).status_code == 200
    response = secured_client.post(
        "/api/v1/chat",
        json={"message": "Bonjour"},
        headers=HEADERS,
    )
    assert response.status_code == 200, response.text


def test_openapi_documents_the_api_key_scheme(secured_client: TestClient):
    schema = secured_client.get("/openapi.json").json()
    assert "APIKeyHeader" in schema["components"]["securitySchemes"]
    assert schema["paths"]["/api/v1/models"]["get"]["security"]
    assert not schema["paths"]["/api/v1/health"]["get"].get("security")


def test_auth_is_disabled_without_api_key(client: TestClient):
    assert client.get("/api/v1/models").status_code == 200
