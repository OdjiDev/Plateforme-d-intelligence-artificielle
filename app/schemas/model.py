from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator

from app.models.enums import ModelStatus, ModelTask
from app.schemas.common import ORMModel


class ModelCreate(BaseModel):
    name: str = Field(
        min_length=2,
        max_length=100,
        pattern=r"^[a-z0-9][a-z0-9._-]*$",
        examples=["sentiment-fr"],
    )
    version: str = Field(
        default="1.0.0",
        min_length=1,
        max_length=32,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._+-]*$",
        examples=["1.0.0"],
    )
    task: ModelTask = ModelTask.TEXT_CLASSIFICATION
    provider: str = Field(default="custom", min_length=1, max_length=50)
    description: str = Field(default="", max_length=2000)
    artifact_path: str | None = Field(default=None, max_length=500)
    config: dict[str, Any] = Field(default_factory=dict)

    @field_validator("artifact_path")
    @classmethod
    def normalize_artifact_path(cls, value: str | None) -> str | None:
        if value is not None:
            value = value.strip().replace("\\", "/").lstrip("/")
            return value or None
        return None


class ModelUpdate(BaseModel):
    description: str | None = Field(default=None, max_length=2000)
    config: dict[str, Any] | None = None


class ModelRead(ORMModel):
    id: str
    name: str
    version: str
    task: ModelTask
    provider: str
    description: str
    artifact_path: str | None
    status: ModelStatus
    config: dict[str, Any]
    is_loaded: bool = False
    created_at: datetime
    updated_at: datetime


class ModelRef(BaseModel):
    id: str
    name: str
    version: str
    task: ModelTask
    provider: str


class ModelListResponse(BaseModel):
    items: list[ModelRead]
    total: int
    limit: int
    offset: int
