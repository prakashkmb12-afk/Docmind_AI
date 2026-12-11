"""Document listing and deletion routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from backend.models.schemas import DeleteDocumentResponse, DocumentListResponse
from backend.services.rag_pipeline import RAGPipeline
from backend.services.vector_store import VectorStoreError

router = APIRouter(tags=["Documents"])


def get_pipeline() -> RAGPipeline:
    raise RuntimeError("RAGPipeline dependency is not initialized.")


@router.get("/documents", response_model=DocumentListResponse)
def list_documents(pipeline: RAGPipeline = Depends(get_pipeline)) -> DocumentListResponse:
    """List all uploaded and indexed PDF documents."""
    try:
        docs = pipeline.list_documents()
        return DocumentListResponse(documents=docs, total_documents=len(docs))
    except VectorStoreError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@router.delete("/documents/{document_id}", response_model=DeleteDocumentResponse)
def delete_document(
    document_id: str,
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> DeleteDocumentResponse:
    """Delete a document and all its associated vectors from ChromaDB."""
    try:
        return pipeline.delete_document(document_id)
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except VectorStoreError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
