from datetime import datetime

from pydantic import BaseModel, Field, field_validator

from app.models.enums import MessageRole
from app.schemas.common import ORMModel
from app.schemas.rag import RAGCitation


class ConversationCreate(BaseModel):
    title: str | None = Field(default=None, max_length=120)

    @field_validator("title")
    @classmethod
    def normalize_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = " ".join(value.split())
        return value or None


class ConversationUpdate(BaseModel):
    title: str = Field(min_length=1, max_length=120)

    @field_validator("title")
    @classmethod
    def normalize_title(cls, value: str) -> str:
        value = " ".join(value.split())
        if not value:
            raise ValueError("Le titre ne peut pas être vide.")
        return value


class MessageRead(ORMModel):
    id: int
    role: MessageRole
    content: str
    citations: list[RAGCitation] = Field(default_factory=list)
    latency_ms: float | None
    created_at: datetime


class ConversationRead(ORMModel):
    id: str
    title: str
    message_count: int = 0
    created_at: datetime
    updated_at: datetime


class ConversationDetail(ConversationRead):
    messages: list[MessageRead]


class ConversationListResponse(BaseModel):
    items: list[ConversationRead]
    total: int
    limit: int
    offset: int


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    conversation_id: str | None = None
    top_k: int | None = Field(default=None, ge=1, le=20)
    min_score: float | None = Field(default=None, ge=0.0, le=1.0)
    max_citations: int = Field(default=3, ge=1, le=5)

    @field_validator("message")
    @classmethod
    def strip_message(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Le message ne peut pas être vide.")
        return value


class ChatResponse(BaseModel):
    conversation_id: str
    conversation_title: str
    user_message: MessageRead
    assistant_message: MessageRead
    citations: list[RAGCitation]
    latency_ms: float
