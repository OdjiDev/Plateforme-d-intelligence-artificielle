from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, Query, Request, Response, UploadFile, status
from sqlalchemy.orm import Session

from app.api.deps import get_db
from app.core.config import Settings
from app.schemas.document import (
    DocumentDetail,
    DocumentListResponse,
    DocumentRead,
    TextDocumentCreate,
)
from app.services.document_service import DocumentService

router = APIRouter(prefix="/documents", tags=["Documents"])


def get_document_service(request: Request, db: Session = Depends(get_db)) -> DocumentService:
    settings: Settings = request.app.state.settings
    return DocumentService(db, settings)


@router.post(
    "/text",
    response_model=DocumentRead,
    status_code=status.HTTP_201_CREATED,
    summary="Indexer un document texte",
)
def create_text_document(
    payload: TextDocumentCreate,
    service: DocumentService = Depends(get_document_service),
) -> DocumentRead:
    return service.ingest_text(payload.title, payload.content)


@router.post(
    "",
    response_model=DocumentRead,
    status_code=status.HTTP_201_CREATED,
    summary="Téléverser et indexer un fichier (TXT, MD, PDF)",
)
async def upload_document(
    request: Request,
    file: Annotated[UploadFile, File(description="Fichier .txt, .md ou .pdf")],
    title: Annotated[str | None, Form(max_length=255)] = None,
    service: DocumentService = Depends(get_document_service),
) -> DocumentRead:
    settings: Settings = request.app.state.settings
    max_size = settings.max_upload_size_bytes
    data = await file.read(max_size + 1)
    await file.close()
    return service.ingest_upload(
        filename=file.filename or "document.txt",
        data=data,
        content_type=file.content_type,
        title=title,
    )


@router.get("", response_model=DocumentListResponse, summary="Lister les documents")
def list_documents(
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    service: DocumentService = Depends(get_document_service),
) -> DocumentListResponse:
    return service.list_documents(limit=limit, offset=offset)


@router.get(
    "/{document_id}",
    response_model=DocumentDetail,
    summary="Détail et chunks d'un document",
)
def get_document(
    document_id: str,
    service: DocumentService = Depends(get_document_service),
) -> DocumentDetail:
    return service.get_document(document_id)


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Supprimer un document et ses chunks",
)
def delete_document(
    document_id: str,
    service: DocumentService = Depends(get_document_service),
) -> Response:
    service.delete_document(document_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
