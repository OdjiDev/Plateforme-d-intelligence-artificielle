from pathlib import Path
from types import SimpleNamespace

import pytest

from app.core.exceptions import ServiceUnavailableError
from app.ml.registry import ModelRuntime
from app.ml.sentiment import DEFAULT_ARTIFACT_PATH, train_sentiment_classifier


def _model(artifact_path: str | None):
    return SimpleNamespace(
        id="model-1",
        name="sentiment-fr",
        version="1.0.0",
        artifact_path=artifact_path,
    )


def test_runtime_loads_caches_and_unloads(tmp_path):
    train_sentiment_classifier(tmp_path / DEFAULT_ARTIFACT_PATH)
    runtime = ModelRuntime(tmp_path)
    model = _model(DEFAULT_ARTIFACT_PATH)

    first = runtime.load(model)
    second = runtime.load(model)
    assert first is second
    assert runtime.is_loaded(model.id)
    assert runtime.loaded_ids() == [model.id]
    assert runtime.unload(model.id) is True
    assert runtime.unload(model.id) is False


def test_runtime_rejects_missing_artifact(tmp_path):
    runtime = ModelRuntime(tmp_path)
    with pytest.raises(ServiceUnavailableError, match="Artefact manquant"):
        runtime.load(_model("missing.joblib"))


def test_runtime_rejects_missing_path(tmp_path):
    runtime = ModelRuntime(tmp_path)
    with pytest.raises(ServiceUnavailableError, match="artefact"):
        runtime.load(_model(None))


def test_runtime_rejects_path_traversal(tmp_path):
    runtime = ModelRuntime(tmp_path / "artifacts")
    with pytest.raises(ServiceUnavailableError, match="dossier autorisé"):
        runtime.load(_model("../../secret.joblib"))


def test_runtime_rejects_corrupted_artifact(tmp_path):
    path: Path = tmp_path / "broken.joblib"
    path.write_bytes(b"broken")
    runtime = ModelRuntime(tmp_path)
    with pytest.raises(ServiceUnavailableError, match="Impossible de charger"):
        runtime.load(_model("broken.joblib"))
