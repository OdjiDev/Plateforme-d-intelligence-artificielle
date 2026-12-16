"""Gestion de l'historique et orchestration du chat RAG."""

from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from app.core.exceptions import NotFoundError
from app.models.base import utcnow
from app.models.conversation import Conversation, Message
from app.models.enums import MessageRole
from app.schemas.conversation import (
    ChatRequest,
    ChatResponse,
    ConversationCreate,
    ConversationDetail,
    ConversationListResponse,
    ConversationRead,
    ConversationUpdate,
    MessageRead,
)
from app.schemas.rag import RAGQueryRequest
from app.services.rag import RagService


def _make_title(message: str) -> str:
    normalized = " ".join(message.split())
    if len(normalized) <= 60:
        return normalized
    cut = normalized.rfind(" ", 0, 60)
    if cut < 30:
        cut = 60
    return normalized[:cut].rstrip(" ,;:") + "…"


class ConversationService:
    def __init__(self, db: Session, rag: RagService) -> None:
        self.db = db
        self.rag = rag

    def _to_read(self, conversation: Conversation, message_count: int) -> ConversationRead:
        return ConversationRead(
            id=conversation.id,
            title=conversation.title,
            message_count=message_count,
            created_at=conversation.created_at,
            updated_at=conversation.updated_at,
        )

    def _get_model(self, conversation_id: str, *, with_messages: bool = False) -> Conversation:
        statement = select(Conversation).where(Conversation.id == conversation_id)
        if with_messages:
            statement = statement.options(selectinload(Conversation.messages))
        conversation = self.db.scalar(statement)
        if conversation is None:
            raise NotFoundError("Conversation", conversation_id)
        return conversation

    def create(self, payload: ConversationCreate | None = None) -> ConversationRead:
        title = payload.title if payload and payload.title else "Nouvelle conversation"
        conversation = Conversation(title=title)
        self.db.add(conversation)
        self.db.commit()
        self.db.refresh(conversation)
        return self._to_read(conversation, 0)

    def list(self, *, limit: int = 20, offset: int = 0) -> ConversationListResponse:
        count_subquery = (
            select(
                Message.conversation_id.label("conversation_id"),
                func.count(Message.id).label("message_count"),
            )
            .group_by(Message.conversation_id)
            .subquery()
        )
        total = self.db.scalar(select(func.count()).select_from(Conversation)) or 0
        rows = self.db.execute(
            select(
                Conversation,
                func.coalesce(count_subquery.c.message_count, 0),
            )
            .outerjoin(
                count_subquery,
                count_subquery.c.conversation_id == Conversation.id,
            )
            .order_by(Conversation.updated_at.desc(), Conversation.created_at.desc())
            .limit(limit)
            .offset(offset)
        ).all()
        return ConversationListResponse(
            items=[self._to_read(conversation, int(count)) for conversation, count in rows],
            total=total,
            limit=limit,
            offset=offset,
        )

    def get(self, conversation_id: str) -> ConversationDetail:
        conversation = self._get_model(conversation_id, with_messages=True)
        return ConversationDetail(
            id=conversation.id,
            title=conversation.title,
            message_count=len(conversation.messages),
            created_at=conversation.created_at,
            updated_at=conversation.updated_at,
            messages=[MessageRead.model_validate(message) for message in conversation.messages],
        )

    def rename(self, conversation_id: str, payload: ConversationUpdate) -> ConversationRead:
        conversation = self._get_model(conversation_id)
        conversation.title = payload.title
        self.db.commit()
        self.db.refresh(conversation)
        message_count = self.db.scalar(
            select(func.count())
            .select_from(Message)
            .where(Message.conversation_id == conversation_id)
        )
        return self._to_read(conversation, int(message_count or 0))

    def delete(self, conversation_id: str) -> None:
        conversation = self._get_model(conversation_id)
        self.db.delete(conversation)
        self.db.commit()

    def chat(self, payload: ChatRequest) -> ChatResponse:
        if payload.conversation_id:
            conversation = self._get_model(payload.conversation_id, with_messages=True)
        else:
            conversation = Conversation(title="Nouvelle conversation")
            self.db.add(conversation)
            self.db.flush()

        is_first_message = len(conversation.messages) == 0
        if is_first_message and conversation.title == "Nouvelle conversation":
            conversation.title = _make_title(payload.message)

        user_message = Message(
            conversation_id=conversation.id,
            role=MessageRole.USER.value,
            content=payload.message,
            citations=[],
        )
        self.db.add(user_message)
        self.db.flush()

        result = self.rag.answer(
            self.db,
            RAGQueryRequest(
                question=payload.message,
                top_k=payload.top_k,
                min_score=payload.min_score,
                max_citations=payload.max_citations,
            ),
        )
        citations = [citation.model_dump(mode="json") for citation in result.citations]
        assistant_message = Message(
            conversation_id=conversation.id,
            role=MessageRole.ASSISTANT.value,
            content=result.answer,
            citations=citations,
            latency_ms=result.latency_ms,
        )
        self.db.add(assistant_message)
        conversation.updated_at = utcnow()
        self.db.commit()
        self.db.refresh(user_message)
        self.db.refresh(assistant_message)
        self.db.refresh(conversation)

        return ChatResponse(
            conversation_id=conversation.id,
            conversation_title=conversation.title,
            user_message=MessageRead.model_validate(user_message),
            assistant_message=MessageRead.model_validate(assistant_message),
            citations=result.citations,
            latency_ms=result.latency_ms,
        )
