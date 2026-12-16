"""Évaluation hors ligne des modèles sur des jeux de référence ou personnalisés."""

from __future__ import annotations

from time import perf_counter
from typing import Any

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from app.core.config import Settings
from app.core.exceptions import NotFoundError
from app.ml.registry import ModelRuntime
from app.ml.sentiment import EVAL_DATASET_PATH, load_labeled_dataset
from app.models.evaluation import EvaluationRun
from app.schemas.evaluation import (
    EvaluationListResponse,
    EvaluationMetrics,
    EvaluationRead,
    EvaluationRequest,
)
from app.schemas.model import ModelRef
from app.services.model_service import ModelService

BUILTIN_DATASETS = {"sentiment-benchmark": EVAL_DATASET_PATH}


class EvaluationService:
    def __init__(self, db: Session, runtime: ModelRuntime, settings: Settings) -> None:
        self.db = db
        self.runtime = runtime
        self.settings = settings
        self.models = ModelService(db, runtime)

    def _to_read(self, run: EvaluationRun) -> EvaluationRead:
        return EvaluationRead(
            id=run.id,
            model=ModelRef.model_validate(run.model),
            dataset_name=run.dataset_name,
            samples_count=run.samples_count,
            metrics=EvaluationMetrics.model_validate(run.metrics),
            duration_ms=run.duration_ms,
            created_at=run.created_at,
        )

    def _load_samples(self, payload: EvaluationRequest) -> tuple[str, list[str], list[str]]:
        if payload.samples:
            dataset_name = payload.dataset or "custom"
            texts = [sample.text for sample in payload.samples]
            labels = [sample.label for sample in payload.samples]
            return dataset_name, texts, labels

        dataset_name = payload.dataset or "sentiment-benchmark"
        dataset_path = BUILTIN_DATASETS.get(dataset_name)
        if dataset_path is None:
            raise NotFoundError("Jeu de données", dataset_name)
        texts, labels = load_labeled_dataset(dataset_path)
        return dataset_name, texts, labels

    def run_evaluation(self, payload: EvaluationRequest) -> EvaluationRead:
        model = self.models.resolve_model(payload.model, payload.version)
        self.models.ensure_usable(model)
        dataset_name, texts, expected_labels = self._load_samples(payload)

        instance = self.runtime.load(model)
        started_at = perf_counter()
        predictions = instance.predict(texts)
        duration_ms = (perf_counter() - started_at) * 1000
        predicted_labels = [prediction.label for prediction in predictions]

        labels = sorted(set(expected_labels) | set(predicted_labels))
        precision, recall, f1, support = precision_recall_fscore_support(
            expected_labels,
            predicted_labels,
            labels=labels,
            average=None,
            zero_division=0,
        )
        precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
            expected_labels,
            predicted_labels,
            labels=labels,
            average="macro",
            zero_division=0,
        )
        matrix = confusion_matrix(expected_labels, predicted_labels, labels=labels)

        per_class = {
            label: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1_score": float(f1[index]),
                "support": int(support[index]),
            }
            for index, label in enumerate(labels)
        }
        metrics: dict[str, Any] = {
            "accuracy": float(accuracy_score(expected_labels, predicted_labels)),
            "precision_macro": float(precision_macro),
            "recall_macro": float(recall_macro),
            "f1_macro": float(f1_macro),
            "per_class": per_class,
            "confusion_matrix": {
                "labels": labels,
                "matrix": matrix.astype(int).tolist(),
            },
            "latency_avg_ms": duration_ms / len(texts),
            "throughput_per_second": len(texts) / (duration_ms / 1000)
            if duration_ms > 0
            else 0.0,
        }

        run = EvaluationRun(
            model_id=model.id,
            dataset_name=dataset_name,
            samples_count=len(texts),
            metrics=metrics,
            duration_ms=duration_ms,
        )
        self.db.add(run)
        self.db.commit()
        self.db.refresh(run)
        return self._to_read(run)

    def list_evaluations(
        self,
        *,
        model_id: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> EvaluationListResponse:
        filters = [EvaluationRun.model_id == model_id] if model_id else []
        total = self.db.scalar(
            select(func.count()).select_from(EvaluationRun).where(*filters)
        ) or 0
        runs = self.db.scalars(
            select(EvaluationRun)
            .where(*filters)
            .options(selectinload(EvaluationRun.model))
            .order_by(EvaluationRun.created_at.desc())
            .limit(limit)
            .offset(offset)
        ).all()
        return EvaluationListResponse(
            items=[self._to_read(run) for run in runs],
            total=total,
            limit=limit,
            offset=offset,
        )

    def get_evaluation(self, evaluation_id: str) -> EvaluationRead:
        run = self.db.scalar(
            select(EvaluationRun)
            .where(EvaluationRun.id == evaluation_id)
            .options(selectinload(EvaluationRun.model))
        )
        if run is None:
            raise NotFoundError("Évaluation", evaluation_id)
        return self._to_read(run)

    def delete_evaluation(self, evaluation_id: str) -> None:
        run = self.db.get(EvaluationRun, evaluation_id)
        if run is None:
            raise NotFoundError("Évaluation", evaluation_id)
        self.db.delete(run)
        self.db.commit()
