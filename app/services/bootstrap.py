"""Amorçage idempotent des modèles intégrés à la plateforme."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.ml.registry import ModelRuntime
from app.ml.sentiment import (
    BUILTIN_MODEL_NAME,
    BUILTIN_MODEL_VERSION,
    DEFAULT_ARTIFACT_PATH,
    TrainingResult,
    train_sentiment_classifier,
)
from app.models.ai_model import AIModel
from app.models.enums import ModelStatus, ModelTask

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class BuiltinModelSpec:
    name: str
    version: str
    task: ModelTask
    provider: str
    description: str
    artifact_path: str
    trainer: Callable[[Path], TrainingResult]


@dataclass(frozen=True, slots=True)
class BootstrapResult:
    created: int
    trained: int
    active_loaded: int


BUILTIN_MODELS = (
    BuiltinModelSpec(
        name=BUILTIN_MODEL_NAME,
        version=BUILTIN_MODEL_VERSION,
        task=ModelTask.TEXT_CLASSIFICATION,
        provider="scikit-learn",
        description=(
            "Classifieur de sentiment français (TF-IDF mots + caractères, "
            "régression logistique) entraîné sur un corpus de démonstration."
        ),
        artifact_path=DEFAULT_ARTIFACT_PATH,
        trainer=train_sentiment_classifier,
    ),
)


def _ensure_artifact(spec: BuiltinModelSpec, runtime: ModelRuntime) -> bool:
    path = runtime.artifact_path(spec.artifact_path)
    if path.is_file():
        return False
    logger.info("Entraînement initial du modèle intégré %s:%s", spec.name, spec.version)
    result = spec.trainer(path)
    logger.info("Modèle entraîné : %s", result.metrics)
    return True


def ensure_builtin_models(db: Session, runtime: ModelRuntime) -> BootstrapResult:
    """Crée les métadonnées et artefacts manquants, sans dupliquer les modèles."""
    created = 0
    trained = 0
    active_loaded = 0

    for spec in BUILTIN_MODELS:
        model = db.scalar(
            select(AIModel).where(AIModel.name == spec.name, AIModel.version == spec.version)
        )

        if model is None:
            if _ensure_artifact(spec, runtime):
                trained += 1
            already_active = db.scalar(
                select(AIModel).where(
                    AIModel.name == spec.name,
                    AIModel.status == ModelStatus.ACTIVE.value,
                )
            )
            model = AIModel(
                name=spec.name,
                version=spec.version,
                task=spec.task.value,
                provider=spec.provider,
                description=spec.description,
                artifact_path=spec.artifact_path,
                status=(
                    ModelStatus.REGISTERED.value
                    if already_active is not None
                    else ModelStatus.ACTIVE.value
                ),
                config={"language": "fr", "builtin": True},
            )
            db.add(model)
            db.commit()
            db.refresh(model)
            created += 1
        elif not runtime.artifact_path(spec.artifact_path).is_file():
            if _ensure_artifact(spec, runtime):
                trained += 1

        if model.status == ModelStatus.ACTIVE.value:
            try:
                runtime.load(model)
                active_loaded += 1
            except Exception:
                logger.exception("Impossible de précharger %s:%s", model.name, model.version)

    return BootstrapResult(created=created, trained=trained, active_loaded=active_loaded)
