"""Recherche documentaire et génération de réponses RAG."""

from __future__ import annotations

import re
import unicodedata
from time import perf_counter

from sqlalchemy.orm import Session

from app.core.config import Settings
from app.schemas.rag import (
    RAGCitation,
    RAGQueryRequest,
    RAGQueryResponse,
    RAGSearchRequest,
    RAGSearchResponse,
    RAGStatsResponse,
    RetrievedChunkRead,
)
from app.services.retrieval import RagIndex, RetrievalHit

NO_ANSWER = "Je ne trouve pas cette information dans les documents indexés."
TOKEN_RE = re.compile(r"[a-z0-9]+")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")
STOPWORDS = {
    "a",
    "au",
    "aux",
    "avec",
    "ce",
    "ces",
    "ceci",
    "cela",
    "comment",
    "dans",
    "de",
    "des",
    "du",
    "elle",
    "en",
    "est",
    "et",
    "eux",
    "il",
    "je",
    "la",
    "le",
    "les",
    "leur",
    "lui",
    "mais",
    "me",
    "mes",
    "moi",
    "mon",
    "ne",
    "nos",
    "notre",
    "nous",
    "on",
    "ou",
    "par",
    "pas",
    "pour",
    "que",
    "quel",
    "quelle",
    "quels",
    "quelles",
    "qui",
    "sa",
    "se",
    "ses",
    "son",
    "sur",
    "ta",
    "te",
    "tes",
    "toi",
    "ton",
    "tu",
    "un",
    "une",
    "vos",
    "votre",
    "vous",
    "y",
    "what",
    "the",
    "is",
    "how",
    "why",
}


def _fold(value: str) -> str:
    return (
        unicodedata.normalize("NFKD", value)
        .encode("ascii", "ignore")
        .decode("ascii")
        .lower()
    )


def _tokens(value: str, *, remove_stopwords: bool = False) -> list[str]:
    tokens = TOKEN_RE.findall(_fold(value))
    if remove_stopwords:
        return [token for token in tokens if token not in STOPWORDS and len(token) > 2]
    return tokens


def _truncate(text: str, limit: int = 360) -> str:
    if len(text) <= limit:
        return text
    cut = text.rfind(" ", 0, limit)
    if cut < limit // 2:
        cut = limit
    return text[:cut].rstrip(" ,;:") + "…"


def _best_sentence(content: str, question: str) -> str:
    sentences = [sentence.strip() for sentence in SENTENCE_RE.split(content) if sentence.strip()]
    if not sentences:
        return _truncate(content)
    question_tokens = set(_tokens(question, remove_stopwords=True))
    best_sentence = sentences[0]
    best_score = -1
    for sentence in sentences:
        overlap = len(question_tokens.intersection(_tokens(sentence)))
        if overlap > best_score:
            best_sentence = sentence
            best_score = overlap
    return _truncate(best_sentence)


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

    def answer(self, db: Session, payload: RAGQueryRequest) -> RAGQueryResponse:
        top_k = payload.top_k or self.settings.default_top_k
        min_score = (
            payload.min_score
            if payload.min_score is not None
            else self.settings.min_retrieval_score
        )
        started_at = perf_counter()
        hits = self.index.search(
            db,
            payload.question,
            top_k=top_k,
            min_score=min_score,
        )
        citations = self._build_citations(payload.question, hits, payload.max_citations)
        if citations:
            answer = "D'après les documents indexés :\n" + "\n".join(
                f"[{citation.index}] {citation.excerpt}" for citation in citations
            )
        else:
            answer = NO_ANSWER
        latency_ms = (perf_counter() - started_at) * 1000
        return RAGQueryResponse(
            question=payload.question,
            answer=answer,
            citations=citations,
            sources_found=len(hits),
            generator="local-extractive",
            latency_ms=round(latency_ms, 3),
        )

    @staticmethod
    def _build_citations(
        question: str,
        hits: list[RetrievalHit],
        max_citations: int,
    ) -> list[RAGCitation]:
        citations: list[RAGCitation] = []
        for hit in hits[:max_citations]:
            citations.append(
                RAGCitation(
                    index=len(citations) + 1,
                    document_id=hit.chunk.document_id,
                    document_title=hit.chunk.document_title,
                    chunk_id=hit.chunk.chunk_id,
                    chunk_index=hit.chunk.chunk_index,
                    score=round(hit.score, 6),
                    excerpt=_best_sentence(hit.chunk.content, question),
                )
            )
        return citations

    def stats(self, db: Session) -> RAGStatsResponse:
        documents, chunks = self.index.stats(db)
        return RAGStatsResponse(documents_indexed=documents, chunks_indexed=chunks)
