"""Recherche documentaire et génération de réponses RAG."""

from __future__ import annotations

from time import perf_counter

from sqlalchemy.orm import Session

from app.core.config import Settings
from app.schemas.rag import (
    RAGSearchRequest,
    RAGSearchResponse,
    RAGStatsResponse,
    RetrievedChunkRead,
)
from app.services.retrieval import RagIndex


class RagService:
    def __init__(self, index: RagIndex, settings: Settings) -> None:
        self.index = index
        self.settings = settings

    def search(self, db: Session, payload: RAGSearchRequest) -> RAGSearchResponse:
        top_k = payload.top_k or self.settings.default_top_k
        min_score = (
            payload.min_score
            if payload.min_score is not None
            else self.settings.min_retrieval_score
        )
        started_at = perf_counter()
        hits = self.index.search(
            db,
            payload.query,
            top_k=top_k,
            min_score=min_score,
        )
        latency_ms = (perf_counter() - started_at) * 1000
        return RAGSearchResponse(
            query=payload.query,
            results=[
                RetrievedChunkRead(
                    document_id=hit.chunk.document_id,
                    document_title=hit.chunk.document_title,
                    chunk_id=hit.chunk.chunk_id,
                    chunk_index=hit.chunk.chunk_index,
                    score=round(hit.score, 6),
                    content=hit.chunk.content,
                )
                for hit in hits
            ],
            total=len(hits),
            latency_ms=round(latency_ms, 3),
        )

    def stats(self, db: Session) -> RAGStatsResponse:
        documents, chunks = self.index.stats(db)
        return RAGStatsResponse(documents_indexed=documents, chunks_indexed=chunks)
