from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        app_env="test",
        database_url=f"sqlite:///{tmp_path / 'test.db'}",
        artifacts_dir=tmp_path / "artifacts",
        upload_dir=tmp_path / "uploads",
        auto_bootstrap=False,
    )


@pytest.fixture
def app(settings: Settings) -> FastAPI:
    return create_app(settings)


@pytest.fixture
def client(app: FastAPI) -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def bootstrapped_client(tmp_path: Path) -> Iterator[TestClient]:
    bootstrapped_settings = Settings(
        _env_file=None,
        app_env="test",
        database_url=f"sqlite:///{tmp_path / 'bootstrapped.db'}",
        artifacts_dir=tmp_path / "bootstrapped-artifacts",
        upload_dir=tmp_path / "bootstrapped-uploads",
        auto_bootstrap=True,
    )
    with TestClient(create_app(bootstrapped_settings)) as test_client:
        yield test_client
