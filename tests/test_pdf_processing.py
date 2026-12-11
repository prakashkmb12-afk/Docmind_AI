"""Tests for PDF validation, text extraction, page metadata, and token-aware chunking."""

from __future__ import annotations

import pytest

from backend.services.pdf_processor import (
    PDFProcessingError,
    extract_pdf_pages,
)
from backend.services.text_chunker import TokenAwareChunker, estimate_token_count
from tests.conftest import (
    ML_BOOK_PAGES,
    build_pdf_bytes,
    build_scanned_image_only_pdf_bytes,
)


def test_extract_valid_ml_pdf_preserves_all_pages_and_metadata(ml_book_pdf_bytes: bytes):
    extracted = extract_pdf_pages("Machine Learning Book.pdf", ml_book_pdf_bytes)

    assert extracted.document_name == "Machine Learning Book.pdf"
    assert extracted.total_pages == len(ML_BOOK_PAGES)
    assert extracted.extracted_pages == len(ML_BOOK_PAGES)
    assert extracted.empty_pages == []
    assert [p.page_number for p in extracted.pages] == [1, 2, 3, 4, 5]
    assert "Gradient Boosting" in extracted.pages[2].text
    assert "complete working process" in extracted.pages[3].text.lower()


def test_rejects_non_pdf_extension(ml_book_pdf_bytes: bytes):
    with pytest.raises(PDFProcessingError, match="Only PDF"):
        extract_pdf_pages("notes.txt", ml_book_pdf_bytes)


def test_rejects_corrupted_pdf():
    with pytest.raises(PDFProcessingError, match="not a valid PDF|corrupted"):
        extract_pdf_pages("broken.pdf", b"%PDF-1.4\ncorrupted-binary-garbage")


def test_rejects_password_protected_pdf():
    locked_bytes = build_pdf_bytes(["Secret page"], password="secret123")
    with pytest.raises(PDFProcessingError, match="password-protected"):
        extract_pdf_pages("locked.pdf", locked_bytes)


def test_detects_scanned_image_only_pdf():
    scanned_bytes = build_scanned_image_only_pdf_bytes()
    with pytest.raises(PDFProcessingError, match="scanned/image-only PDF"):
        extract_pdf_pages("scanned.pdf", scanned_bytes)


def test_token_aware_chunking_preserves_metadata_and_limits(ml_book_pdf_bytes: bytes):
    extracted = extract_pdf_pages("Machine Learning Book.pdf", ml_book_pdf_bytes)
    chunker = TokenAwareChunker(chunk_size_tokens=90, chunk_overlap_tokens=15)
    chunks = chunker.chunk_pages(
        document_id="doc123",
        document_name=extracted.document_name,
        pages=extracted.pages,
    )

    assert len(chunks) > len(extracted.pages)
    for chunk in chunks:
        assert chunk.document_id == "doc123"
        assert chunk.document_name == "Machine Learning Book.pdf"
        assert 1 <= chunk.page_number <= extracted.total_pages
        assert chunk.chunk_id.startswith(f"doc123_p{chunk.page_number}_c")
        assert chunk.token_count == estimate_token_count(chunk.chunk_text)
        assert chunk.token_count <= 115  # respects budget including small merge tolerance
        meta = chunk.to_metadata()
        assert meta["page_number"] == chunk.page_number
        assert meta["document_id"] == "doc123"
