"""Tests for semantic retrieval, cosine similarity conversion, and relevance calibration."""

from __future__ import annotations

from backend.models.schemas import ChatMessage, DocumentMetadata
from backend.services.embedding_service import EmbeddingService
from backend.services.pdf_processor import extract_pdf_pages
from backend.services.relevance_validator import RelevanceValidator
from backend.services.retrieval_service import RetrievalService
from backend.services.text_chunker import TokenAwareChunker
from backend.services.vector_store import VectorStoreService


def _seed_ml_store(temp_settings, ml_book_pdf_bytes, embedding_service) -> VectorStoreService:
    store = VectorStoreService(
        chroma_db_dir=temp_settings.chroma_db_dir,
        registry_path=temp_settings.registry_path,
        upload_dir=temp_settings.upload_dir,
        collection_name=temp_settings.collection_name,
    )
    extracted = extract_pdf_pages("Machine Learning Book.pdf", ml_book_pdf_bytes)
    chunks = TokenAwareChunker(220, 40).chunk_pages("doc_ml", extracted.document_name, extracted.pages)
    embeddings = embedding_service.embed_documents([c.chunk_text for c in chunks])
    store.add_document(
        DocumentMetadata(
            document_id="doc_ml",
            document_name=extracted.document_name,
            file_hash=extracted.file_hash,
            total_pages=extracted.total_pages,
            extracted_pages=extracted.extracted_pages,
            total_chunks=len(chunks),
            file_size_bytes=extracted.file_size_bytes,
            uploaded_at="2026-12-11T00:00:00Z",
        ),
        chunks,
        embeddings,
    )
    return store


def test_semantic_retrieval_and_relevance_validation_on_real_ml_pdf(
    temp_settings,
    ml_book_pdf_bytes: bytes,
    shared_embedding_service: EmbeddingService,
):
    store = _seed_ml_store(temp_settings, ml_book_pdf_bytes, shared_embedding_service)
    retriever = RetrievalService(shared_embedding_service, store, default_top_k=4, default_strategy="mmr")
    validator = RelevanceValidator(similarity_threshold=0.35)

    # 1. Supported question -> should retrieve Gradient Boosting pages (3 and 4)
    q_gb, chunks_gb = retriever.retrieve("What is Gradient Boosting?")
    val_gb = validator.validate(q_gb, chunks_gb)
    assert val_gb.is_relevant is True
    assert val_gb.max_similarity >= 0.45
    assert any(c.page_number in (3, 4) for c in val_gb.accepted_chunks)

    # 2. Multi-chunk process question -> should pull Page 3 & Page 4
    q_proc, chunks_proc = retriever.retrieve("Explain the complete working process of Gradient Boosting.")
    val_proc = validator.validate(q_proc, chunks_proc)
    assert val_proc.is_relevant is True
    retrieved_pages = {c.page_number for c in val_proc.accepted_chunks}
    assert 4 in retrieved_pages

    # 3. Unrelated question -> must fail relevance validation before LLM call
    q_qc, chunks_qc = retriever.retrieve("What is Quantum Computing?")
    val_qc = validator.validate(q_qc, chunks_qc)
    assert val_qc.is_relevant is False

    # 4. General knowledge question -> must fail relevance validation
    q_pm, chunks_pm = retriever.retrieve("Who is the current Prime Minister of India?")
    val_pm = validator.validate(q_pm, chunks_pm)
    assert val_pm.is_relevant is False

    # 5. Follow-up pronoun question -> resolves using history to fetch Gradient Boosting advantages (page 4)
    history = [
        ChatMessage(role="user", content="What is Gradient Boosting?"),
        ChatMessage(role="assistant", content="Gradient Boosting is a sequential ensemble technique."),
    ]
    q_follow, chunks_follow = retriever.retrieve("Explain its advantages.", history=history)
    val_follow = validator.validate(q_follow, chunks_follow)
    assert "Gradient Boosting" in q_follow
    assert val_follow.is_relevant is True
    assert any("Advantages of Gradient Boosting" in c.chunk_text for c in val_follow.accepted_chunks)
