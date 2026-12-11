"""PDF validation and page-level text extraction using PyMuPDF (fitz)."""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List

import fitz

logger = logging.getLogger(__name__)


class PDFProcessingError(Exception):
    """Raised when an uploaded PDF fails validation or text extraction."""


@dataclass(frozen=True)
class ExtractedPage:
    """Extracted text and metadata for a single PDF page."""

    page_number: int
    text: str
    has_images: bool = False


@dataclass(frozen=True)
class ExtractedPDF:
    """Result of validating and extracting text from a PDF document."""

    document_name: str
    file_hash: str
    file_size_bytes: int
    total_pages: int
    extracted_pages: int
    empty_pages: List[int]
    image_only_pages: int
    pages: List[ExtractedPage]


def compute_file_hash(file_bytes: bytes) -> str:
    """Return SHA-256 hex digest of raw PDF bytes for deduplication."""
    return hashlib.sha256(file_bytes).hexdigest()


def sanitize_filename(filename: str) -> str:
    """Sanitize uploaded filename to prevent path traversal."""
    base_name = Path(filename or "document.pdf").name
    cleaned = re.sub(r"[^A-Za-z0-9._\- ]+", "_", base_name).strip()
    if not cleaned.lower().endswith(".pdf"):
        cleaned = f"{cleaned}.pdf"
    return cleaned or "document.pdf"


def clean_extracted_text(text: str) -> str:
    """Normalize whitespace and hyphenation artifacts while keeping paragraphs."""
    if not text:
        return ""
    text = text.replace("\x00", "")
    # Rejoin soft-hyphenated line breaks common in textbooks
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    # Normalize carriage returns and excessive blank lines
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def validate_pdf_bytes(
    filename: str,
    file_bytes: bytes,
    max_upload_size_mb: int = 25,
) -> str:
    """Validate file extension, size, non-emptiness, and PDF magic header."""
    if not filename or not filename.lower().endswith(".pdf"):
        raise PDFProcessingError(
            "Invalid file format. Only PDF (.pdf) files are supported."
        )
    if not file_bytes:
        raise PDFProcessingError("Uploaded PDF file is empty.")

    max_bytes = max_upload_size_mb * 1024 * 1024
    if len(file_bytes) > max_bytes:
        raise PDFProcessingError(
            f"File '{filename}' exceeds the maximum allowed size of {max_upload_size_mb} MB."
        )

    if not file_bytes.lstrip()[:8].startswith(b"%PDF-"):
        raise PDFProcessingError(
            f"File '{filename}' is not a valid PDF document (invalid file header)."
        )

    return sanitize_filename(filename)


def extract_pdf_pages(
    filename: str,
    file_bytes: bytes,
    max_upload_size_mb: int = 25,
) -> ExtractedPDF:
    """Validate and extract page-level text from a PDF using PyMuPDF."""
    safe_name = validate_pdf_bytes(filename, file_bytes, max_upload_size_mb)
    file_hash = compute_file_hash(file_bytes)

    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        logger.warning("Failed to open PDF '%s': %s", safe_name, exc)
        raise PDFProcessingError(
            f"Could not read '{safe_name}'. The PDF may be corrupted or malformed."
        ) from exc

    try:
        if doc.is_encrypted or doc.needs_pass:
            raise PDFProcessingError(
                f"'{safe_name}' is password-protected. Please remove the password and upload again."
            )

        total_pages = len(doc)
        if total_pages == 0:
            raise PDFProcessingError(f"'{safe_name}' contains zero pages.")

        extracted: List[ExtractedPage] = []
        empty_pages: List[int] = []
        image_only_pages = 0

        for idx in range(total_pages):
            page_num = idx + 1
            page = doc[idx]
            raw_text = page.get_text("text") or ""
            cleaned = clean_extracted_text(raw_text)
            has_images = len(page.get_images(full=False)) > 0

            if not cleaned:
                empty_pages.append(page_num)
                if has_images:
                    image_only_pages += 1
                continue

            extracted.append(
                ExtractedPage(
                    page_number=page_num,
                    text=cleaned,
                    has_images=has_images,
                )
            )

        if not extracted:
            if image_only_pages > 0:
                raise PDFProcessingError(
                    f"'{safe_name}' appears to be a scanned/image-only PDF that requires OCR. "
                    "No extractable text was found."
                )
            raise PDFProcessingError(
                f"'{safe_name}' contains no extractable text."
            )

        return ExtractedPDF(
            document_name=safe_name,
            file_hash=file_hash,
            file_size_bytes=len(file_bytes),
            total_pages=total_pages,
            extracted_pages=len(extracted),
            empty_pages=empty_pages,
            image_only_pages=image_only_pages,
            pages=extracted,
        )
    finally:
        doc.close()
