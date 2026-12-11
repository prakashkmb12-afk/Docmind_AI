"""FastAPI application entry point for DocuMind AI."""

from __future__ import annotations

import logging
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.config import Settings, configure_logging, get_settings
from backend.routes import chat, documents, upload
from backend.services.rag_pipeline import RAGPipeline

logger = logging.getLogger(__name__)


def create_app(
    settings: Optional[Settings] = None,
    pipeline: Optional[RAGPipeline] = None,
) -> FastAPI:
    """Create and configure the DocuMind AI FastAPI application."""
    active_settings = settings or get_settings()
    configure_logging(active_settings.log_level)

    active_pipeline = pipeline or RAGPipeline(settings=active_settings)

    app = FastAPI(
        title="DocuMind AI API",
        description="Strict PDF-grounded Retrieval-Augmented Generation (RAG) backend.",
        version="1.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _get_pipeline() -> RAGPipeline:
        return active_pipeline

    app.dependency_overrides[upload.get_pipeline] = _get_pipeline
    app.dependency_overrides[documents.get_pipeline] = _get_pipeline
    app.dependency_overrides[chat.get_pipeline] = _get_pipeline

    app.include_router(upload.router)
    app.include_router(documents.router)
    app.include_router(chat.router)

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        logger.exception("Unhandled server exception on %s", request.url.path)
        return JSONResponse(
            status_code=500,
            content={"detail": "An internal server error occurred. Please try again."},
        )

    return app


app = create_app()
