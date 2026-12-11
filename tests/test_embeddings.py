"""Tests for Sentence Transformers embedding generation and ChromaDB storage."""

from __future__ import annotations

import numpy as np

from backend.models.schemas import DocumentMetadata
from backend.services.embedding_service import EmbeddingService
from backend.services.pdf_processor import extract_pdf_pages
from backend.services.text_chunker import TokenAwareChunker
from backend.services.vector_store import VectorStoreService


def test_embedding_dimensions_and_normalization(shared_embedding_service: EmbeddingService):
    doc_vecs = shared_embedding_service.embed_documents(
        [
            "Gradient Boosting builds weak decision trees sequentially.",
            "Quantum computing uses qubits and superposition.",
        ]
    )
    query_vec = shared_embedding_service.embed_query("What is Gradient Boosting?")

    assert len(doc_vecs) == 2
    assert len(doc_vecs[0]) == 384
    assert len(query_vec) == 384

    # Normalized vectors should have L2 norm ~1.0
    assert abs(np.linalg.norm(query_vec) - 1.0) < 1e-4
    sim_ml = float(np.dot(query_vec, doc_vecs[0]))
    sim_qc = float(np.dot(query_vec, doc_vecs[1]))
    assert sim_ml > sim_qc


def test_chromadb_persistence_and_deletion(
    temp_settings,
    ml_book_pdf_bytes: bytes,
    shared_embedding_service: EmbeddingService,
):
    store = VectorStoreService(
        chroma_db_dir=temp_settings.chroma_db_dir,
        registry_path=temp_settings.registry_path,
        upload_dir=temp_settings.upload_dir,
        collection_name=temp_settings.collection_name,
    )

    extracted = extract_pdf_pages("Machine Learning Book.pdf", ml_book_pdf_bytes)
    chunks = TokenAwareChunker(350, 60).chunk_pages("doc_ml_1", extracted.document_name, extracted.pages)
    embeddings = shared_embedding_service.embed_documents([c.chunk_text for c in chunks])

    meta = DocumentMetadata(
        document_id="doc_ml_1",
        document_name=extracted.document_name,
        file_hash=extracted.file_hash,
        total_pages=extracted.total_pages,
        extracted_pages=extracted.extracted_pages,
        total_chunks=len(chunks),
        file_size_bytes=extracted.file_size_bytes,
        uploaded_at="2026-12-11T00:00:00Z",
    )
    store.add_document(meta, chunks, embeddings)
    assert store.count_vectors() == len(chunks)

    # Simulate application restart with a fresh VectorStoreService pointing to same disk path
    restarted_store = VectorStoreService(
        chroma_db_dir=temp_settings.chroma_db_dir,
        registry_path=temp_settings.registry_path,
        upload_dir=temp_settings.upload_dir,
        collection_name=temp_settings.collection_name,
    )
    assert restarted_store.count_vectors() == len(chunks)
    assert len(restarted_store.list_documents()) == 1

    # Delete document and verify vectors are removed
    deleted_name, deleted_count = restarted_store.delete_document("doc_ml_1")
    assert deleted_name == "Machine Learning Book.pdf"
    assert deleted_count == len(chunks)
    assert restarted_store.count_vectors() == 0
    assert restarted_store.list_documents() == []
