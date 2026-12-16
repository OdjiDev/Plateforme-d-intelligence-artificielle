from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from app.core.config import Settings
from app.main import create_app
from app.ml.sentiment import DEFAULT_ARTIFACT_PATH
from app.models import AIModel
from app.services.bootstrap import ensure_builtin_models


def _bootstrapped_client(tmp_path: Path) -> tuple[TestClient, FastAPI]:
    settings = Settings(
        _env_file=None,
        app_env="test",
        database_url=f"sqlite:///{tmp_path / 'bootstrap.db'}",
        artifacts_dir=tmp_path / "artifacts",
        upload_dir=tmp_path / "uploads",
        auto_bootstrap=True,
    )
    app = create_app(settings)
    return TestClient(app), app


def test_bootstrap_registers_and_loads_builtin_model(tmp_path):
    with _bootstrapped_client(tmp_path)[0] as client:
        response = client.get("/api/v1/models")
        assert response.status_code == 200
        models = response.json()["items"]
        assert len(models) == 1
        assert models[0]["name"] == "sentiment-fr"
        assert models[0]["status"] == "active"
        assert models[0]["is_loaded"] is True
        assert (tmp_path / "artifacts" / DEFAULT_ARTIFACT_PATH).is_file()


def test_bootstrap_is_idempotent(tmp_path):
    test_client, app = _bootstrapped_client(tmp_path)
    with test_client:
        with app.state.session_factory() as db:
            first = ensure_builtin_models(db, app.state.model_runtime)
            second = ensure_builtin_models(db, app.state.model_runtime)
            count = db.scalar(select(func.count()).select_from(AIModel))
        assert first.created == 0
        assert first.trained == 0
        assert second.created == 0
        assert count == 1
