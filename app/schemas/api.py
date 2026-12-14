from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class ErrorDetail(BaseModel):
    """Structured field-level validation error detail."""

    location: list[str]
    message: str
    type: str


class ErrorResponse(BaseModel):
    """Standardized JSON error response schema."""

    error: str
    message: str
    request_id: str | None = None
    details: list[ErrorDetail] | list[dict[str, Any]] | None = None


class HealthResponse(BaseModel):
    """Public service health status response."""

    status: Literal["ok", "degraded"]
    app_name: str
    environment: str
    version: str
    database: Literal["connected", "unavailable"]
    timestamp: datetime


class AuthCheckResponse(BaseModel):
    """Response returned by the protected /auth-check endpoint."""

    authenticated: bool
    department: str
    allowed_departments: list[str]
    admin_required: bool = False
    admin_authorized: bool = True
    request_id: str | None = None


class DocumentIngestResponse(BaseModel):
    """Document ingestion response payload."""

    document_id: UUID
    filename: str
    department: str
    file_type: str
    file_size: int
    sha256_hash: str
    status: str
    chunk_count: int
    already_exists: bool = False
    created_at: datetime


class DocumentSummary(BaseModel):
    """Document metadata representation."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    filename: str
    department: str
    file_type: str
    file_size: int
    status: str
    chunk_count: int
    embedding_model: str
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime


class DocumentListResponse(BaseModel):
    """Paginated/listed document collection response."""

    items: list[DocumentSummary]
    total: int


class DocumentDeleteResponse(BaseModel):
    """Document deletion confirmation response."""

    document_id: UUID
    filename: str
    department: str
    deleted: bool = True


class QueryRequest(BaseModel):
    """Grounded RAG question request."""

    question: str = Field(..., min_length=3, max_length=2000)
    department: str | None = Field(default=None, max_length=100)
    top_k: int = Field(default=4, ge=1, le=10)


class Citation(BaseModel):
    """Grounded source citation derived from stored metadata."""

    document_id: UUID
    filename: str
    chunk_uid: str
    page_number: int | None = None
    section_title: str | None = None
    score: float | None = None


class RetrievedChunk(BaseModel):
    """Retrieved and reranked evidence chunk."""

    chunk_uid: str
    document_id: UUID
    filename: str
    department: str
    page_number: int | None = None
    section_title: str | None = None
    content: str
    score: float | None = None


class QueryResponse(BaseModel):
    """Grounded answer response with citations and refusal guard indicator."""

    answer: str
    citations: list[Citation] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    hallucination_guard_triggered: bool = False
    model: str | None = None
    request_id: str | None = None
