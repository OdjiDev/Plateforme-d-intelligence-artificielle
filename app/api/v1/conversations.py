from fastapi import APIRouter, Depends, Query, Request, Response, status
from sqlalchemy.orm import Session

from app.api.deps import get_db
from app.core.config import Settings
from app.schemas.conversation import (
    ConversationCreate,
    ConversationDetail,
    ConversationListResponse,
    ConversationRead,
    ConversationUpdate,
)
from app.services.conversation_service import ConversationService
from app.services.rag import RagService

router = APIRouter(prefix="/conversations", tags=["Conversations"])


def get_conversation_service(
    request: Request,
    db: Session = Depends(get_db),
) -> ConversationService:
    settings: Settings = request.app.state.settings
    rag = RagService(request.app.state.rag_index, settings)
    return ConversationService(db, rag)


@router.post(
    "",
    response_model=ConversationRead,
    status_code=status.HTTP_201_CREATED,
    summary="Créer une conversation",
)
def create_conversation(
    payload: ConversationCreate | None = None,
    service: ConversationService = Depends(get_conversation_service),
) -> ConversationRead:
    return service.create(payload)


@router.get("", response_model=ConversationListResponse, summary="Lister les conversations")
def list_conversations(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    service: ConversationService = Depends(get_conversation_service),
) -> ConversationListResponse:
    return service.list(limit=limit, offset=offset)


@router.get(
    "/{conversation_id}",
    response_model=ConversationDetail,
    summary="Historique complet d'une conversation",
)
def get_conversation(
    conversation_id: str,
    service: ConversationService = Depends(get_conversation_service),
) -> ConversationDetail:
    return service.get(conversation_id)


@router.patch(
    "/{conversation_id}",
    response_model=ConversationRead,
    summary="Renommer une conversation",
)
def rename_conversation(
    conversation_id: str,
    payload: ConversationUpdate,
    service: ConversationService = Depends(get_conversation_service),
) -> ConversationRead:
    return service.rename(conversation_id, payload)


@router.delete(
    "/{conversation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Supprimer une conversation et ses messages",
)
def delete_conversation(
    conversation_id: str,
    service: ConversationService = Depends(get_conversation_service),
) -> Response:
    service.delete(conversation_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
