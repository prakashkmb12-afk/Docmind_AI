"""End-to-end RAG pipeline orchestration separating business logic from API routes."""

from __future__ import annotations

import logging
import threading
import uuid
from datetime import datetime, timezone
from typing import Dict, List, Optional

from backend.config import (
    EMPTY_QUESTION_MESSAGE,
    FALLBACK_NO_ANSWER,
    GREETING_RESPONSE,
    Settings,
    get_settings,
)
from backend.models.schemas import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    DeleteDocumentResponse,
    DocumentMetadata,
    HealthResponse,
    UploadItemResult,
)
from backend.services.answer_validator import AnswerValidator
from backend.services.context_builder import ContextBuilder
from backend.services.embedding_service import EmbeddingService, EmbeddingServiceError
from backend.services.llm_service import GroqLLMService
from backend.services.pdf_processor import PDFProcessingError, extract_pdf_pages
from backend.services.relevance_validator import RelevanceValidator, is_greeting_message
from backend.services.retrieval_service import RetrievalService, is_overview_query
from backend.services.text_chunker import TokenAwareChunker
from backend.services.vector_store import VectorStoreError, VectorStoreService

logger = logging.getLogger(__name__)


class InputValidationError(ValueError):
    """Raised when incoming user input violates length or format constraints."""


class RAGPipeline:
    """Coordinates ingestion, retrieval, guardrails, LLM generation, and validation."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        embedding_service: Optional[EmbeddingService] = None,
        vector_store: Optional[VectorStoreService] = None,
        llm_service: Optional[GroqLLMService] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.embedding_service = embedding_service or EmbeddingService(
            model_name=self.settings.embedding_model,
            expected_dimension=self.settings.embedding_dimension,
        )
        self.vector_store = vector_store or VectorStoreService(
            chroma_db_dir=self.settings.chroma_db_dir,
            registry_path=self.settings.registry_path,
            upload_dir=self.settings.upload_dir,
            collection_name=self.settings.collection_name,
        )
        self.chunker = TokenAwareChunker(
            chunk_size_tokens=self.settings.chunk_size_tokens,
            chunk_overlap_tokens=self.settings.chunk_overlap_tokens,
        )
        self.retrieval_service = RetrievalService(
            embedding_service=self.embedding_service,
            vector_store=self.vector_store,
            default_top_k=self.settings.top_k,
            default_strategy=self.settings.retrieval_strategy,
            mmr_lambda=self.settings.mmr_lambda,
        )
        self.relevance_validator = RelevanceValidator(
            similarity_threshold=self.settings.similarity_threshold,
        )
        self.context_builder = ContextBuilder(
            max_context_tokens=self.settings.max_context_tokens,
        )
        self.llm_service = llm_service or GroqLLMService(
            api_key=self.settings.groq_api_key,
            model=self.settings.groq_model,
            temperature=self.settings.groq_temperature,
            max_tokens=self.settings.groq_max_tokens,
        )
        self.answer_validator = AnswerValidator()

        self._sessions: Dict[str, List[ChatMessage]] = {}
        self._session_lock = threading.Lock()

    def ingest_pdf(self, filename: str, file_bytes: bytes) -> UploadItemResult:
        """Validate, extract, chunk, embed, and store a single PDF document."""
        try:
            extracted = extract_pdf_pages(
                filename=filename,
                file_bytes=file_bytes,
                max_upload_size_mb=self.settings.max_upload_size_mb,
            )
        except PDFProcessingError as exc:
            return UploadItemResult(
                document_name=filename or "unknown.pdf",
                status="failed",
                message=str(exc),
            )

        existing = self.vector_store.get_document_by_hash(extracted.file_hash)
        if existing is not None:
            return UploadItemResult(
                document_name=existing.document_name,
                document_id=existing.document_id,
                status="duplicate",
                message=(
                    f"'{existing.document_name}' has already been processed "
                    f"({existing.total_chunks} chunks across {existing.total_pages} pages)."
                ),
                total_pages=existing.total_pages,
                total_chunks=existing.total_chunks,
            )

        document_id = uuid.uuid4().hex[:12]
        saved_path = self.settings.upload_dir / f"{document_id}_{extracted.document_name}"
        saved_path.parent.mkdir(parents=True, exist_ok=True)
        saved_path.write_bytes(file_bytes)

        try:
            chunks = self.chunker.chunk_pages(
                document_id=document_id,
                document_name=extracted.document_name,
                pages=extracted.pages,
            )
            if not chunks:
                raise PDFProcessingError(
                    f"No valid text chunks could be created from '{extracted.document_name}'."
                )

            embeddings = self.embedding_service.embed_documents(
                [c.chunk_text for c in chunks]
            )
            doc_meta = DocumentMetadata(
                document_id=document_id,
                document_name=extracted.document_name,
                file_hash=extracted.file_hash,
                total_pages=extracted.total_pages,
                extracted_pages=extracted.extracted_pages,
                total_chunks=len(chunks),
                file_size_bytes=extracted.file_size_bytes,
                uploaded_at=datetime.now(timezone.utc).isoformat(),
                status="ready",
            )
            self.vector_store.add_document(doc_meta, chunks, embeddings)

            warning_suffix = ""
            if extracted.empty_pages:
                warning_suffix = (
                    f" ({len(extracted.empty_pages)} page(s) had no extractable text.)"
                )

            return UploadItemResult(
                document_name=doc_meta.document_name,
                document_id=doc_meta.document_id,
                status="processed",
                message=(
                    f"Successfully indexed {doc_meta.total_chunks} chunks from "
                    f"{doc_meta.extracted_pages}/{doc_meta.total_pages} pages.{warning_suffix}"
                ),
                total_pages=doc_meta.total_pages,
                total_chunks=doc_meta.total_chunks,
            )
        except (PDFProcessingError, EmbeddingServiceError, VectorStoreError) as exc:
            if saved_path.exists():
                saved_path.unlink(missing_ok=True)
            return UploadItemResult(
                document_name=extracted.document_name,
                status="failed",
                message=str(exc),
            )
        except Exception as exc:
            logger.exception("Unexpected error ingesting PDF '%s'", filename)
            if saved_path.exists():
                saved_path.unlink(missing_ok=True)
            return UploadItemResult(
                document_name=extracted.document_name,
                status="failed",
                message="Unexpected error while processing the PDF document.",
            )

    def answer_question(self, request: ChatRequest) -> ChatResponse:
        """Process a user question through retrieval, guardrails, LLM, and validation."""
        question = (request.question or "").strip()
        session_id = request.session_id or "default"

        if not question:
            return ChatResponse(
                answer=EMPTY_QUESTION_MESSAGE,
                grounded=False,
                llm_called=False,
                fallback_reason="empty_question",
                sources=[],
                passages=[],
                session_id=session_id,
            )

        if is_greeting_message(question):
            return ChatResponse(
                answer=GREETING_RESPONSE,
                grounded=False,
                llm_called=False,
                fallback_reason="greeting_response",
                sources=[],
                passages=[],
                session_id=session_id,
            )

        if len(question) > self.settings.max_question_length:
            raise InputValidationError(
                f"Question exceeds maximum allowed length of "
                f"{self.settings.max_question_length} characters."
            )

        if self.vector_store.count_vectors(request.document_ids) == 0:
            return ChatResponse(
                answer=FALLBACK_NO_ANSWER,
                grounded=False,
                llm_called=False,
                fallback_reason="no_documents_indexed",
                sources=[],
                passages=[],
                session_id=session_id,
            )

        active_history = request.history
        if active_history is None:
            active_history = self._get_history(session_id)

        active_threshold = (
            request.similarity_threshold
            if request.similarity_threshold is not None
            else self.settings.similarity_threshold
        )
        resolved_query, retrieved = self.retrieval_service.retrieve(
            question=question,
            document_ids=request.document_ids,
            history=active_history,
            top_k=request.top_k,
            strategy=request.retrieval_strategy,
            similarity_threshold=active_threshold,
        )

        relevance = self.relevance_validator.validate(
            resolved_query=resolved_query,
            chunks=retrieved,
            threshold_override=request.similarity_threshold,
            is_overview=is_overview_query(resolved_query),
        )

        if not relevance.is_relevant:
            return ChatResponse(
                answer=FALLBACK_NO_ANSWER,
                grounded=False,
                llm_called=False,
                fallback_reason=relevance.reason,
                sources=[],
                passages=[],
                session_id=session_id,
            )

        built_context = self.context_builder.build(relevance.accepted_chunks)
        if not built_context.used_chunks:
            return ChatResponse(
                answer=FALLBACK_NO_ANSWER,
                grounded=False,
                llm_called=False,
                fallback_reason="empty_context_after_filter",
                sources=[],
                passages=[],
                session_id=session_id,
            )

        raw_answer = self.llm_service.generate_answer(
            question=question,
            context_text=built_context.context_text,
            history=active_history,
            unsupported_subtopics=relevance.unsupported_subtopics,
        )

        validation = self.answer_validator.validate(
            raw_answer=raw_answer,
            used_chunks=built_context.used_chunks,
            unsupported_subtopics=relevance.unsupported_subtopics,
        )

        if not validation.grounded:
            return ChatResponse(
                answer=FALLBACK_NO_ANSWER,
                grounded=False,
                llm_called=True,
                fallback_reason=validation.reason,
                sources=[],
                passages=[],
                session_id=session_id,
            )

        self._append_history(session_id, question, validation.answer)

        return ChatResponse(
            answer=validation.answer,
            grounded=True,
            llm_called=True,
            fallback_reason=None,
            sources=built_context.sources,
            passages=built_context.passages,
            session_id=session_id,
        )

    def list_documents(self) -> List[DocumentMetadata]:
        return self.vector_store.list_documents()

    def delete_document(self, document_id: str) -> DeleteDocumentResponse:
        doc_name, deleted_chunks = self.vector_store.delete_document(document_id)
        return DeleteDocumentResponse(
            document_id=document_id,
            document_name=doc_name,
            deleted_chunks=deleted_chunks,
            message=f"Deleted '{doc_name}' and {deleted_chunks} associated vector chunks.",
        )

    def reset_history(self, session_id: Optional[str] = None) -> str:
        with self._session_lock:
            if session_id:
                self._sessions.pop(session_id, None)
                return f"Cleared conversation history for session '{session_id}'."
            self._sessions.clear()
            return "Cleared all conversation histories."

    def health(self) -> HealthResponse:
        docs = self.vector_store.list_documents()
        total_vectors = self.vector_store.count_vectors()
        return HealthResponse(
            status="healthy",
            embedding_model=self.settings.embedding_model,
            llm_model=self.settings.groq_model,
            groq_configured=self.llm_service.is_configured(),
            total_documents=len(docs),
            total_vectors=total_vectors,
        )

    def _get_history(self, session_id: str) -> List[ChatMessage]:
        with self._session_lock:
            return list(self._sessions.get(session_id, []))

    def _append_history(self, session_id: str, question: str, answer: str) -> None:
        with self._session_lock:
            history = self._sessions.setdefault(session_id, [])
            history.append(ChatMessage(role="user", content=question))
            history.append(ChatMessage(role="assistant", content=answer))
            # Keep bounded history in memory
            if len(history) > 20:
                self._sessions[session_id] = history[-20:]
