from pydantic import BaseModel, Field, field_validator


class RAGSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000, examples=["Qu'est-ce que le RAG ?"])
    top_k: int | None = Field(default=None, ge=1, le=20)
    min_score: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("query")
    @classmethod
    def strip_query(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("La requête ne peut pas être vide.")
        return value


class RetrievedChunkRead(BaseModel):
    document_id: str
    document_title: str
    chunk_id: int
    chunk_index: int
    score: float
    content: str


class RAGSearchResponse(BaseModel):
    query: str
    results: list[RetrievedChunkRead]
    total: int
    latency_ms: float


class RAGStatsResponse(BaseModel):
    documents_indexed: int
    chunks_indexed: int
