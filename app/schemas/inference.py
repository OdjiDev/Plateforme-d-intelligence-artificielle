from typing import Any

from pydantic import BaseModel, Field, field_validator

from app.schemas.model import ModelRef


class InferenceRequest(BaseModel):
    model: str = Field(
        min_length=1,
        max_length=100,
        description="Nom du modèle actif, ou identifiant UUID, ou nom avec version.",
        examples=["sentiment-fr"],
    )
    version: str | None = Field(default=None, max_length=32, examples=["1.0.0"])
    inputs: list[str] = Field(
        min_length=1,
        max_length=256,
        description="Textes à analyser (traitement par lot).",
        examples=[["J'adore ce service.", "Je déteste ce produit."]],
    )
    parameters: dict[str, Any] = Field(default_factory=dict)

    @field_validator("inputs")
    @classmethod
    def validate_inputs(cls, values: list[str]) -> list[str]:
        cleaned = [value.strip() for value in values]
        if any(not value for value in cleaned):
            raise ValueError("Chaque entrée doit contenir du texte.")
        if any(len(value) > 5000 for value in cleaned):
            raise ValueError("Une entrée ne peut pas dépasser 5000 caractères.")
        return cleaned


class PredictionResponse(BaseModel):
    label: str
    score: float = Field(ge=0.0, le=1.0)
    scores: dict[str, float] = Field(default_factory=dict)


class InferenceResponse(BaseModel):
    model: ModelRef
    predictions: list[PredictionResponse]
    batch_size: int
    latency_ms: float
