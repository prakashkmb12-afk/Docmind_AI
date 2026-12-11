"""Chat, conversation reset, and health routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from backend.models.schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    ResetRequest,
    ResetResponse,
)
from backend.services.embedding_service import EmbeddingServiceError
from backend.services.llm_service import LLMConfigurationError, LLMServiceError
from backend.services.rag_pipeline import InputValidationError, RAGPipeline
from backend.services.vector_store import VectorStoreError

router = APIRouter(tags=["Chat"])


def get_pipeline() -> RAGPipeline:
    raise RuntimeError("RAGPipeline dependency is not initialized.")


@router.post("/chat", response_model=ChatResponse)
def chat_with_documents(
    payload: ChatRequest,
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> ChatResponse:
    """Answer user questions strictly from uploaded PDF documents."""
    try:
        return pipeline.answer_question(payload)
    except InputValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except LLMConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except LLMServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc
    except (VectorStoreError, EmbeddingServiceError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@router.post("/reset", response_model=ResetResponse)
def reset_conversation(
    payload: ResetRequest | None = None,
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> ResetResponse:
    """Clear conversation history for a session or all sessions."""
    session_id = payload.session_id if payload else None
    msg = pipeline.reset_history(session_id)
    return ResetResponse(status="ok", message=msg)


@router.get("/health", response_model=HealthResponse)
def health_check(pipeline: RAGPipeline = Depends(get_pipeline)) -> HealthResponse:
    """Return service health and indexed vector counts."""
    try:
        return pipeline.health()
    except VectorStoreError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
