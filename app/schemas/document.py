from datetime import datetime

from pydantic import BaseModel, Field, field_validator

from app.models.enums import DocumentSource, DocumentStatus
from app.schemas.common import ORMModel


class TextDocumentCreate(BaseModel):
    title: str = Field(min_length=1, max_length=255, examples=["Guide RAG"])
    content: str = Field(min_length=1, examples=["Le RAG combine recherche et génération."])
    source: str | None = Field(default=None, max_length=255)

    @field_validator("title", "content")
    @classmethod
    def strip_required(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("La valeur ne peut pas être vide.")
        return value


class DocumentChunkRead(ORMModel):
    id: int
    chunk_index: int
    content: str
    char_count: int


class DocumentRead(ORMModel):
    id: str
    title: str
    filename: str | None
    content_type: str | None
    source_type: DocumentSource
    status: DocumentStatus
    char_count: int
    chunk_count: int
    created_at: datetime
    updated_at: datetime


class DocumentDetail(DocumentRead):
    chunks: list[DocumentChunkRead]


class DocumentListResponse(BaseModel):
    items: list[DocumentRead]
    total: int
    limit: int
    offset: int
