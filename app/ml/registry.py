"""Runtime d'inférence : chargement paresseux et cache des artefacts."""

from __future__ import annotations

import threading
from pathlib import Path

from app.core.exceptions import ServiceUnavailableError
from app.ml.base import BaseAIModel
from app.ml.sentiment import load_sentiment_model
from app.models.ai_model import AIModel


class ModelRuntime:
    """Garde les modèles chargés en mémoire, avec un accès thread-safe."""

    def __init__(self, artifacts_dir: Path) -> None:
        self.artifacts_dir = Path(artifacts_dir).resolve()
        self._loaded: dict[str, BaseAIModel] = {}
        self._lock = threading.RLock()

    def artifact_path(self, relative_path: str) -> Path:
        """Résout un chemin relatif sans autoriser la sortie du dossier d'artefacts."""
        candidate = (self.artifacts_dir / relative_path).resolve()
        try:
            candidate.relative_to(self.artifacts_dir)
        except ValueError as exc:
            raise ServiceUnavailableError(
                "Le chemin de l'artefact sort du dossier autorisé."
            ) from exc
        return candidate

    def load(self, model: AIModel) -> BaseAIModel:
        with self._lock:
            cached = self._loaded.get(model.id)
            if cached is not None:
                return cached
            if not model.artifact_path:
                raise ServiceUnavailableError(
                    f"Le modèle '{model.name}:{model.version}' n'a pas d'artefact entraîné."
                )

            path = self.artifact_path(model.artifact_path)
            if not path.is_file():
                raise ServiceUnavailableError(
                    f"Artefact manquant pour '{model.name}:{model.version}'."
                )
            try:
                instance = load_sentiment_model(path)
            except (OSError, ValueError) as exc:
                raise ServiceUnavailableError(
                    f"Impossible de charger le modèle '{model.name}:{model.version}'."
                ) from exc

            self._loaded[model.id] = instance
            return instance

    def unload(self, model_id: str) -> bool:
        with self._lock:
            return self._loaded.pop(model_id, None) is not None

    def is_loaded(self, model_id: str) -> bool:
        with self._lock:
            return model_id in self._loaded

    def loaded_ids(self) -> list[str]:
        with self._lock:
            return list(self._loaded)
