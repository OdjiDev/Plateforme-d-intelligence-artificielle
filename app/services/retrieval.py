"""Index TF-IDF en mémoire et recherche par similarité cosinus."""

from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from app.models.document import Document, DocumentChunk
from app.models.enums import DocumentStatus


@dataclass(frozen=True, slots=True)
class IndexedChunk:
    chunk_id: int
    document_id: str
    document_title: str
    chunk_index: int
    content: str


@dataclass(frozen=True, slots=True)
class RetrievalHit:
    chunk: IndexedChunk
    score: float


class TfidfRetriever:
    """Recherche lexicale avancée : mots et bigrammes, normalisation L2."""

    def __init__(self) -> None:
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix = None
        self._chunks: list[IndexedChunk] = []

    def build(self, chunks: list[IndexedChunk]) -> None:
        self._chunks = chunks
        if not chunks:
            self._vectorizer = None
            self._matrix = None
            return
        self._vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
        )
        self._matrix = self._vectorizer.fit_transform([chunk.content for chunk in chunks])

    def search(self, query: str, *, top_k: int, min_score: float) -> list[RetrievalHit]:
        if not self._chunks or self._vectorizer is None or self._matrix is None:
            return []
        query_vector = self._vectorizer.transform([query])
        scores = (self._matrix @ query_vector.T).toarray().ravel()
        if scores.size == 0:
            return []

        candidate_indexes = np.argsort(-scores)[: max(top_k, 0)]
        hits: list[RetrievalHit] = []
        for index in candidate_indexes:
            score = float(scores[index])
            if score <= 0 or score < min_score:
                continue
            hits.append(RetrievalHit(chunk=self._chunks[int(index)], score=score))
        return hits


class RagIndex:
    """Cache d'index avec détection automatique des changements en base."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory
        self._retriever = TfidfRetriever()
        self._fingerprint: tuple[int, ...] | None = None
        self._lock = threading.RLock()

    @staticmethod
    def _database_fingerprint(db: Session) -> tuple[int, ...]:
        chunks = db.execute(
            select(
                func.count(DocumentChunk.id),
                func.coalesce(func.max(DocumentChunk.id), 0),
                func.coalesce(func.sum(DocumentChunk.char_count), 0),
            )
        ).one()
        documents = db.execute(
            select(
                func.count(Document.id),
                func.coalesce(func.sum(Document.char_count), 0),
            )
        ).one()
        return tuple(int(value) for value in (*chunks, *documents))

    def _load_chunks(self, db: Session) -> list[IndexedChunk]:
        rows = db.execute(
            select(DocumentChunk, Document.title)
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(Document.status == DocumentStatus.INDEXED.value)
            .order_by(DocumentChunk.id)
        ).all()
        return [
            IndexedChunk(
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                document_title=title,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
            )
            for chunk, title in rows
        ]

    def ensure_ready(self, db: Session) -> None:
        fingerprint = self._database_fingerprint(db)
        if fingerprint == self._fingerprint:
            return
        self._retriever.build(self._load_chunks(db))
        self._fingerprint = fingerprint

    def search(
        self,
        db: Session,
        query: str,
        *,
        top_k: int,
        min_score: float,
    ) -> list[RetrievalHit]:
        with self._lock:
            self.ensure_ready(db)
            return self._retriever.search(query, top_k=top_k, min_score=min_score)

    def stats(self, db: Session) -> tuple[int, int]:
        documents = db.scalar(
            select(func.count())
            .select_from(Document)
            .where(Document.status == DocumentStatus.INDEXED.value)
        )
        chunks = db.scalar(
            select(func.count())
            .select_from(DocumentChunk)
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(Document.status == DocumentStatus.INDEXED.value)
        )
        return int(documents or 0), int(chunks or 0)
