"""Ingestion et gestion des documents indexables."""

from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from app.core.config import Settings
from app.core.exceptions import NotFoundError, PayloadTooLargeError, UnprocessableEntityError
from app.models.document import Document, DocumentChunk
from app.models.enums import DocumentSource, DocumentStatus
from app.schemas.document import (
    DocumentDetail,
    DocumentListResponse,
    DocumentRead,
)
from app.services.chunking import normalize_text, split_text
from app.services.document_processor import ExtractedDocument, extract_document


class DocumentService:
    def __init__(self, db: Session, settings: Settings) -> None:
        self.db = db
        self.settings = settings

    def _persist(
        self,
        *,
        title: str,
        text: str,
        filename: str | None,
        content_type: str | None,
        source_type: DocumentSource,
    ) -> DocumentRead:
        normalized = normalize_text(text)
        if not normalized:
            raise UnprocessableEntityError("Le document ne contient aucun texte exploitable.")
        if len(normalized) > self.settings.max_document_chars:
            raise PayloadTooLargeError(
                f"Le document dépasse la limite de {self.settings.max_document_chars} caractères."
            )

        chunks = split_text(
            normalized,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        if not chunks:
            raise UnprocessableEntityError("Le document ne contient aucun texte exploitable.")

        document = Document(
            title=title.strip()[:255] or "Document sans titre",
            filename=filename,
            content_type=content_type,
            source_type=source_type.value,
            status=DocumentStatus.INDEXED.value,
            char_count=len(normalized),
            chunk_count=len(chunks),
        )
        document.chunks = [
            DocumentChunk(
                chunk_index=index,
                content=chunk,
                char_count=len(chunk),
            )
            for index, chunk in enumerate(chunks)
        ]
        self.db.add(document)
        self.db.commit()
        self.db.refresh(document)
        return DocumentRead.model_validate(document)

    def ingest_text(self, title: str, content: str) -> DocumentRead:
        return self._persist(
            title=title,
            text=content,
            filename=None,
            content_type="text/plain",
            source_type=DocumentSource.TEXT,
        )

    def ingest_upload(
        self,
        *,
        filename: str,
        data: bytes,
        content_type: str | None,
        title: str | None = None,
    ) -> DocumentRead:
        extracted: ExtractedDocument = extract_document(
            filename=filename,
            data=data,
            max_size_bytes=self.settings.max_upload_size_bytes,
            content_type=content_type,
            title=title,
        )
        return self._persist(
            title=extracted.title,
            text=extracted.text,
            filename=extracted.filename,
            content_type=extracted.content_type,
            source_type=DocumentSource.UPLOAD,
        )

    def list_documents(self, *, limit: int = 50, offset: int = 0) -> DocumentListResponse:
        total = self.db.scalar(select(func.count()).select_from(Document)) or 0
        documents = self.db.scalars(
            select(Document).order_by(Document.created_at.desc()).limit(limit).offset(offset)
        ).all()
        return DocumentListResponse(
            items=[DocumentRead.model_validate(document) for document in documents],
            total=total,
            limit=limit,
            offset=offset,
        )

    def get_document(self, document_id: str) -> DocumentDetail:
        document = self.db.scalar(
            select(Document)
            .where(Document.id == document_id)
            .options(selectinload(Document.chunks))
        )
        if document is None:
            raise NotFoundError("Document", document_id)
        return DocumentDetail.model_validate(document)

    def delete_document(self, document_id: str) -> None:
        document = self.db.get(Document, document_id)
        if document is None:
            raise NotFoundError("Document", document_id)
        self.db.delete(document)
        self.db.commit()
