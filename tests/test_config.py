from pathlib import Path

import pytest
from pydantic import ValidationError

from app.core.config import Settings, get_settings


def _settings(tmp_path: Path, **overrides) -> Settings:
    values = {
        "database_url": f"sqlite:///{tmp_path / 'test.db'}",
        "artifacts_dir": tmp_path / "artifacts",
        "upload_dir": tmp_path / "uploads",
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


def test_default_settings_are_valid(tmp_path):
    settings = _settings(tmp_path)
    assert settings.app_name
    assert settings.api_v1_prefix == "/api/v1"
    assert settings.max_batch_size == 32
    assert settings.api_key is None


def test_settings_can_be_overridden_by_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("MAX_BATCH_SIZE", "8")
    monkeypatch.setenv("DEFAULT_TOP_K", "6")
    monkeypatch.setenv("API_KEY", "  secret-key  ")
    settings = Settings(
        _env_file=None,
        database_url=f"sqlite:///{tmp_path / 'test.db'}",
        artifacts_dir=tmp_path / "artifacts",
        upload_dir=tmp_path / "uploads",
    )
    assert settings.max_batch_size == 8
    assert settings.default_top_k == 6
    assert settings.api_key == "secret-key"


def test_empty_api_key_is_normalized_to_none(tmp_path):
    settings = _settings(tmp_path, api_key="   ")
    assert settings.api_key is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("api/v1/", "/api/v1"), ("/api/v2///", "/api/v2"), ("/v1", "/v1")],
)
def test_api_prefix_is_normalized(tmp_path, raw, expected):
    settings = _settings(tmp_path, api_v1_prefix=raw)
    assert settings.api_v1_prefix == expected


def test_api_prefix_cannot_be_root(tmp_path):
    with pytest.raises(ValidationError):
        _settings(tmp_path, api_v1_prefix="/")


def test_chunk_overlap_must_be_smaller_than_chunk_size(tmp_path):
    with pytest.raises(ValidationError, match="chunk_overlap"):
        _settings(tmp_path, chunk_size=200, chunk_overlap=200)


def test_ensure_directories_creates_workspace(tmp_path):
    settings = _settings(tmp_path)
    settings.ensure_directories()
    assert settings.artifacts_dir.is_dir()
    assert settings.upload_dir.is_dir()
    assert (tmp_path).is_dir()


def test_get_settings_is_cached():
    assert get_settings() is get_settings()
