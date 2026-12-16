from fastapi import APIRouter, Depends, Request
from sqlalchemy.orm import Session

from app.api.deps import get_db
from app.core.config import Settings
from app.schemas.rag import RAGSearchRequest, RAGSearchResponse, RAGStatsResponse
from app.services.rag import RagService

router = APIRouter(prefix="/rag", tags=["Recherche & RAG"])


def get_rag_service(request: Request) -> RagService:
    settings: Settings = request.app.state.settings
    return RagService(request.app.state.rag_index, settings)


@router.post(
    "/search",
    response_model=RAGSearchResponse,
    summary="Rechercher les passages les plus pertinents",
)
def search_documents(
    payload: RAGSearchRequest,
    db: Session = Depends(get_db),
    service: RagService = Depends(get_rag_service),
) -> RAGSearchResponse:
    return service.search(db, payload)


@router.get("/stats", response_model=RAGStatsResponse, summary="Statistiques de l'index")
def index_stats(
    db: Session = Depends(get_db),
    service: RagService = Depends(get_rag_service),
) -> RAGStatsResponse:
    return service.stats(db)
