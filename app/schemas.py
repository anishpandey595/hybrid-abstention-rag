"""Strict Pydantic v2 request and response schemas."""

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator


class AbstentionDecision(str, Enum):
    """Decision state emitted by the Two-Layer Abstention Gate."""

    ANSWERED = "ANSWERED"
    ABSTAIN_LOW_RETRIEVAL = "ABSTAIN_LOW_RETRIEVAL"
    ABSTAIN_UNGROUNDED = "ABSTAIN_UNGROUNDED"
    ABSTAIN_INJECTION = "ABSTAIN_INJECTION"


class DocumentInput(BaseModel):
    """Knowledge base document schema."""

    doc_id: str = Field(..., min_length=1, max_length=128)
    title: str = Field(..., min_length=1, max_length=300)
    category: str = Field(default="general", min_length=1, max_length=100)
    content: str = Field(..., min_length=1, max_length=20000)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("doc_id", "title", "category", "content")
    @classmethod
    def strip_and_require_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be blank or whitespace-only.")
        return cleaned


class Citation(BaseModel):
    """Source citation attached to an answered query."""

    doc_id: str
    title: str
    category: str
    snippet: str
    score: float = Field(..., ge=0.0, le=1.0)


class RetrievalScoreDetail(BaseModel):
    """Per-document scoring breakdown across BM25, Dense, RRF, and Reranker."""

    doc_id: str
    bm25_score: float = Field(..., ge=0.0, le=1.0)
    dense_score: float = Field(..., ge=0.0, le=1.0)
    rrf_score: float = Field(..., ge=0.0, le=1.0)
    rerank_score: float = Field(..., ge=0.0, le=1.0)


class QueryRequest(BaseModel):
    """Incoming RAG query payload."""

    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=3, ge=1, le=10)
    use_byok_llm: bool = False
    strict_abstention: bool = True

    @field_validator("query")
    @classmethod
    def require_non_blank_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Query must not be blank.")
        return cleaned


class QueryResponse(BaseModel):
    """Structured RAG response with abstention gate telemetry and citations."""

    query: str
    decision: AbstentionDecision
    abstained: bool
    answer: str
    abstention_reason: Optional[str] = None
    citations: list[Citation] = Field(default_factory=list)
    retrieval_scores: list[RetrievalScoreDetail] = Field(default_factory=list)
    grounding_score: float = Field(default=0.0, ge=0.0, le=1.0)
    confidence_score: float = Field(default=0.0, ge=0.0, le=1.0)
    backend_used: str = "extractive"
    vector_engine: str = "numpy"
    latency_ms: float = Field(..., ge=0.0)


class IngestRequest(BaseModel):
    """Batch document ingestion payload."""

    documents: list[DocumentInput] = Field(..., min_length=1, max_length=500)
    replace_existing: bool = False


class IngestResponse(BaseModel):
    """Response returned after indexing documents."""

    ingested_count: int = Field(..., ge=0)
    total_documents: int = Field(..., ge=0)
    vector_engine: str
    latency_ms: float = Field(..., ge=0.0)


class HealthResponse(BaseModel):
    """Service health and index readiness response."""

    status: str
    version: str
    documents_indexed: int = Field(..., ge=0)
    vector_engine: str
    byok_configured: bool


class MetricsResponse(BaseModel):
    """In-memory runtime telemetry counters."""

    total_queries: int = Field(..., ge=0)
    answered_count: int = Field(..., ge=0)
    abstained_low_retrieval: int = Field(..., ge=0)
    abstained_ungrounded: int = Field(..., ge=0)
    abstained_injection: int = Field(..., ge=0)
    abstention_rate: float = Field(..., ge=0.0, le=1.0)
    total_ingested_batches: int = Field(..., ge=0)
    documents_indexed: int = Field(..., ge=0)
    avg_latency_ms: float = Field(..., ge=0.0)
    p95_latency_ms: float = Field(..., ge=0.0)
