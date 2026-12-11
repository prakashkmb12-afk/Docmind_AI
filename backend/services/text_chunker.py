"""Token-aware, sentence-respecting text chunking service."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Callable, List, Optional

from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.services.pdf_processor import ExtractedPage

logger = logging.getLogger(__name__)

_TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


@dataclass(frozen=True)
class DocumentChunk:
    """A single chunk with full provenance metadata."""

    chunk_id: str
    document_id: str
    document_name: str
    page_number: int
    chunk_index: int
    token_count: int
    chunk_text: str

    def to_metadata(self) -> dict:
        """Return ChromaDB-compatible flat metadata dictionary."""
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "document_name": self.document_name,
            "page_number": int(self.page_number),
            "chunk_index": int(self.chunk_index),
            "token_count": int(self.token_count),
            "chunk_text": self.chunk_text,
        }


def estimate_token_count(text: str) -> int:
    """Estimate subword token count cleanly without requiring network access.

    Approximates WordPiece tokenization (all-MiniLM-L6-v2) by splitting words,
    punctuation, and long tokens (>6 chars) into subword-like units.
    """
    if not text:
        return 0
    tokens = _TOKEN_PATTERN.findall(text)
    count = 0
    for tok in tokens:
        if len(tok) <= 6:
            count += 1
        else:
            count += max(1, (len(tok) + 4) // 5)
    return count


class TokenAwareChunker:
    """Splits page text into overlapping token-bounded chunks preserving sentence boundaries."""

    def __init__(
        self,
        chunk_size_tokens: int = 350,
        chunk_overlap_tokens: int = 60,
        token_counter: Optional[Callable[[str], int]] = None,
    ) -> None:
        if chunk_size_tokens <= 0:
            raise ValueError("chunk_size_tokens must be positive.")
        if chunk_overlap_tokens < 0 or chunk_overlap_tokens >= chunk_size_tokens:
            raise ValueError("chunk_overlap_tokens must be >= 0 and < chunk_size_tokens.")

        self.chunk_size_tokens = chunk_size_tokens
        self.chunk_overlap_tokens = chunk_overlap_tokens
        self.token_counter = token_counter or estimate_token_count

        self._splitter = RecursiveCharacterTextSplitter(
            separators=["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""],
            chunk_size=chunk_size_tokens,
            chunk_overlap=chunk_overlap_tokens,
            length_function=self.token_counter,
            is_separator_regex=False,
            keep_separator=True,
        )

    def chunk_pages(
        self,
        document_id: str,
        document_name: str,
        pages: List[ExtractedPage],
    ) -> List[DocumentChunk]:
        """Chunk extracted pages while preserving page numbers and document identifiers."""
        chunks: List[DocumentChunk] = []
        global_index = 0

        for page in pages:
            page_text = (page.text or "").strip()
            if not page_text:
                continue

            raw_pieces = self._splitter.split_text(page_text)
            merged_pieces = self._merge_tiny_fragments(raw_pieces)

            for piece in merged_pieces:
                cleaned_piece = piece.strip()
                if not cleaned_piece:
                    continue
                chunk_id = f"{document_id}_p{page.page_number}_c{global_index}"
                tok_count = self.token_counter(cleaned_piece)
                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        document_id=document_id,
                        document_name=document_name,
                        page_number=page.page_number,
                        chunk_index=global_index,
                        token_count=tok_count,
                        chunk_text=cleaned_piece,
                    )
                )
                global_index += 1

        return chunks

    def _merge_tiny_fragments(self, pieces: List[str]) -> List[str]:
        """Merge very short trailing fragments into the preceding chunk if within budget."""
        if len(pieces) <= 1:
            return pieces

        merged: List[str] = []
        max_merged_tokens = int(self.chunk_size_tokens * 1.15)
        for piece in pieces:
            stripped = piece.strip()
            if not stripped:
                continue
            if (
                merged
                and self.token_counter(stripped) < 20
                and self.token_counter(f"{merged[-1]} {stripped}") <= max_merged_tokens
            ):
                merged[-1] = f"{merged[-1]} {stripped}".strip()
            else:
                merged.append(stripped)
        return merged
