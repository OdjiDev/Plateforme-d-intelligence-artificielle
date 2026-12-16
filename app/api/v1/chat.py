from fastapi import APIRouter, Depends, Request
from sqlalchemy.orm import Session

from app.api.deps import get_db
from app.core.config import Settings
from app.schemas.conversation import ChatRequest, ChatResponse
from app.services.conversation_service import ConversationService
from app.services.rag import RagService

router = APIRouter(prefix="/chat", tags=["Conversations"])


def get_chat_service(request: Request, db: Session = Depends(get_db)) -> ConversationService:
    settings: Settings = request.app.state.settings
    rag = RagService(request.app.state.rag_index, settings)
    return ConversationService(db, rag)


@router.post(
    "",
    response_model=ChatResponse,
    summary="Discuter avec l'assistant documentaire (RAG)",
)
def chat(
    payload: ChatRequest,
    service: ConversationService = Depends(get_chat_service),
) -> ChatResponse:
    return service.chat(payload)
