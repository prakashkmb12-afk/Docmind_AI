"""Pydantic request, response, and domain models for DocuMind AI."""

from __future__ import annotations

from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class DocumentMetadata(BaseModel):
    """Metadata for an uploaded and indexed PDF document."""

    document_id: str
    document_name: str
    file_hash: str
    total_pages: int
    extracted_pages: int
    total_chunks: int
    file_size_bytes: int
    uploaded_at: str
    status: str = "ready"


class UploadItemResult(BaseModel):
    """Per-file outcome returned by POST /upload."""

    document_name: str
    document_id: Optional[str] = None
    status: Literal["processed", "duplicate", "failed"]
    message: str
    total_pages: int = 0
    total_chunks: int = 0


class UploadResponse(BaseModel):
    """Response model for PDF upload endpoint."""

    results: List[UploadItemResult]
    processed_count: int
    duplicate_count: int
    failed_count: int


class DocumentListResponse(BaseModel):
    """Response model for listing stored documents."""

    documents: List[DocumentMetadata]
    total_documents: int


class DeleteDocumentResponse(BaseModel):
    """Response model for deleting a document and its vectors."""

    document_id: str
    document_name: str
    deleted_chunks: int
    message: str


class ChatMessage(BaseModel):
    """Conversation turn used for follow-up question disambiguation."""

    role: Literal["user", "assistant"]
    content: str


class SourceReference(BaseModel):
    """Verifiable source passage reference returned alongside an answer."""

    document_id: str
    document_name: str
    page_number: int
    chunk_id: str
    similarity: float
    distance: float
    excerpt: str


class DocumentCitationSummary(BaseModel):
    """Aggregated page-level citation per document."""

    document_id: str
    document_name: str
    pages: List[int]


class ChatRequest(BaseModel):
    """Request payload for POST /chat."""

    question: str = Field(..., description="User natural-language question.")
    session_id: str = Field(default="default", max_length=100)
    document_ids: Optional[List[str]] = Field(
        default=None,
        description="Optional list of document IDs to scope vector search.",
    )
    history: Optional[List[ChatMessage]] = Field(
        default=None,
        description="Optional conversation history used only for follow-up disambiguation.",
    )
    top_k: Optional[int] = Field(default=None, ge=1, le=20)
    similarity_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    retrieval_strategy: Optional[Literal["semantic", "mmr"]] = None


class ChatResponse(BaseModel):
    """Response payload for POST /chat."""

    answer: str
    grounded: bool
    llm_called: bool
    fallback_reason: Optional[str] = None
    sources: List[DocumentCitationSummary] = Field(default_factory=list)
    passages: List[SourceReference] = Field(default_factory=list)
    session_id: str


class ResetRequest(BaseModel):
    """Optional session scope for resetting conversation history."""

    session_id: Optional[str] = None


class ResetResponse(BaseModel):
    """Response payload for POST /reset."""

    status: str
    message: str


class HealthResponse(BaseModel):
    """Health check response without exposing secrets."""

    status: str
    embedding_model: str
    llm_model: str
    groq_configured: bool
    total_documents: int
    total_vectors: int
