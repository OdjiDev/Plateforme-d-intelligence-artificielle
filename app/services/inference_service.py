"""Orchestration de l'inférence : résolution du modèle, cache, mesure de latence."""

from time import perf_counter

from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import UnprocessableEntityError
from app.ml.registry import ModelRuntime
from app.models.enums import ModelTask
from app.schemas.inference import InferenceRequest, InferenceResponse, PredictionResponse
from app.schemas.model import ModelRef
from app.services.model_service import ModelService


class InferenceService:
    def __init__(self, db: Session, runtime: ModelRuntime, settings: Settings) -> None:
        self.db = db
        self.runtime = runtime
        self.settings = settings
        self.models = ModelService(db, runtime)

    def predict(self, payload: InferenceRequest) -> InferenceResponse:
        if len(payload.inputs) > self.settings.max_batch_size:
            raise UnprocessableEntityError(
                f"Le lot dépasse la taille maximale de {self.settings.max_batch_size} entrées."
            )

        model = self.models.resolve_model(payload.model, payload.version)
        self.models.ensure_usable(model)
        if model.task != ModelTask.TEXT_CLASSIFICATION.value:
            raise UnprocessableEntityError(
                f"La tâche '{model.task}' n'est pas encore supportée par l'API d'inférence."
            )

        instance = self.runtime.load(model)
        started_at = perf_counter()
        predictions = instance.predict(payload.inputs, payload.parameters)
        latency_ms = (perf_counter() - started_at) * 1000

        return InferenceResponse(
            model=ModelRef.model_validate(model),
            predictions=[
                PredictionResponse(
                    label=prediction.label,
                    score=prediction.score,
                    scores=prediction.scores,
                )
                for prediction in predictions
            ],
            batch_size=len(predictions),
            latency_ms=round(latency_ms, 3),
        )
