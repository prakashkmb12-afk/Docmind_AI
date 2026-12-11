"""Upload route for ingesting PDF documents."""

from __future__ import annotations

from typing import List

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from backend.models.schemas import UploadItemResult, UploadResponse
from backend.services.rag_pipeline import RAGPipeline

router = APIRouter(tags=["Upload"])


def get_pipeline() -> RAGPipeline:
    """Dependency placeholder overridden in main application."""
    raise RuntimeError("RAGPipeline dependency is not initialized.")


@router.post("/upload", response_model=UploadResponse)
async def upload_pdfs(
    files: List[UploadFile] = File(...),
    pipeline: RAGPipeline = Depends(get_pipeline),
) -> UploadResponse:
    """Upload, validate, extract, chunk, embed, and store one or more PDF files."""
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Please provide at least one PDF file to upload.",
        )

    results: List[UploadItemResult] = []
    for upload in files:
        content = await upload.read()
        result = pipeline.ingest_pdf(
            filename=upload.filename or "document.pdf",
            file_bytes=content,
        )
        results.append(result)

    processed_count = sum(1 for r in results if r.status == "processed")
    duplicate_count = sum(1 for r in results if r.status == "duplicate")
    failed_count = sum(1 for r in results if r.status == "failed")

    if processed_count == 0 and duplicate_count == 0 and failed_count > 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=results[0].message,
        )

    return UploadResponse(
        results=results,
        processed_count=processed_count,
        duplicate_count=duplicate_count,
        failed_count=failed_count,
    )
