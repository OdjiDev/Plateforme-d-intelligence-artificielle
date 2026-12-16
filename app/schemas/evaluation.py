from datetime import datetime

from pydantic import BaseModel, Field, field_validator

from app.schemas.model import ModelRef


class LabeledSample(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    label: str = Field(min_length=1, max_length=50)

    @field_validator("text", "label")
    @classmethod
    def strip_value(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("La valeur ne peut pas être vide.")
        return value


class EvaluationRequest(BaseModel):
    model: str = Field(min_length=1, max_length=100, examples=["sentiment-fr"])
    version: str | None = Field(default=None, max_length=32)
    dataset: str | None = Field(
        default=None,
        max_length=120,
        description="Nom du jeu de référence, ou libellé libre si `samples` est fourni.",
        examples=["sentiment-benchmark"],
    )
    samples: list[LabeledSample] | None = Field(
        default=None,
        min_length=1,
        max_length=500,
        description="Échantillons étiquetés personnalisés. Prioritaire sur `dataset`.",
    )


class PerClassMetrics(BaseModel):
    precision: float
    recall: float
    f1_score: float
    support: int


class ConfusionMatrix(BaseModel):
    labels: list[str]
    matrix: list[list[int]]


class EvaluationMetrics(BaseModel):
    accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    per_class: dict[str, PerClassMetrics]
    confusion_matrix: ConfusionMatrix
    latency_avg_ms: float
    throughput_per_second: float


class EvaluationRead(BaseModel):
    id: str
    model: ModelRef
    dataset_name: str
    samples_count: int
    metrics: EvaluationMetrics
    duration_ms: float
    created_at: datetime


class EvaluationListResponse(BaseModel):
    items: list[EvaluationRead]
    total: int
    limit: int
    offset: int
