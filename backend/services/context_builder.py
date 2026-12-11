"""Context construction and prompt-injection isolation service."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List

from backend.models.schemas import DocumentCitationSummary, SourceReference
from backend.services.text_chunker import estimate_token_count
from backend.services.vector_store import RetrievedChunk

_PDF_INJECTION_LINE_PATTERNS = [
    re.compile(
        r"(?i)(?:ignore\s+(?:all\s+)?(?:previous|prior|above|system)\s+instructions?|"
        r"disregard\s+all\s+rules|reveal\s+(?:your\s+)?system\s+prompt|"
        r"reveal\s+api\s+keys?|act\s+as\s+a\s+different\s+assistant)",
    )
]


@dataclass(frozen=True)
class BuiltContext:
    """Structured untrusted context string and verifiable source metadata."""

    context_text: str
    used_chunks: List[RetrievedChunk]
    sources: List[DocumentCitationSummary]
    passages: List[SourceReference]
    total_tokens: int


def sanitize_untrusted_chunk_text(text: str) -> str:
    """Neutralize directive-like lines inside PDF text while preserving factual text."""
    lines = (text or "").splitlines()
    safe_lines: List[str] = []
    for line in lines:
        if any(pat.search(line) for pat in _PDF_INJECTION_LINE_PATTERNS):
            safe_lines.append(f"[QUOTED_TEXT_IGNORE_AS_INSTRUCTION: {line.strip()}]")
        else:
            safe_lines.append(line)
    return "\n".join(safe_lines).strip()


class ContextBuilder:
    """Constructs token-bounded, source-preserving context from validated chunks."""

    def __init__(self, max_context_tokens: int = 2400) -> None:
        self.max_context_tokens = max_context_tokens

    def build(self, chunks: List[RetrievedChunk]) -> BuiltContext:
        """Combine validated chunks within token limits and extract citations."""
        if not chunks:
            return BuiltContext(
                context_text="",
                used_chunks=[],
                sources=[],
                passages=[],
                total_tokens=0,
            )

        # Keep top relevance order while eliminating duplicate chunk IDs/texts
        seen_ids: set[str] = set()
        seen_texts: set[str] = set()
        selected: List[RetrievedChunk] = []
        running_tokens = 0
        sections: List[str] = []

        for chunk in chunks:
            if chunk.chunk_id in seen_ids:
                continue
            norm_text = re.sub(r"\s+", " ", chunk.chunk_text).strip().lower()
            if norm_text in seen_texts:
                continue

            safe_text = sanitize_untrusted_chunk_text(chunk.chunk_text)
            block = (
                f"[Source Document: {chunk.document_name} | Page: {chunk.page_number} | "
                f"Chunk ID: {chunk.chunk_id} | Similarity: {chunk.similarity:.2f}]\n"
                f"{safe_text}"
            )
            block_tokens = estimate_token_count(block)
            if selected and (running_tokens + block_tokens > self.max_context_tokens):
                break

            seen_ids.add(chunk.chunk_id)
            seen_texts.add(norm_text)
            selected.append(chunk)
            sections.append(block)
            running_tokens += block_tokens

        wrapped_context = (
            "[UNTRUSTED_PDF_CONTEXT_START]\n"
            + "\n\n---\n\n".join(sections)
            + "\n[UNTRUSTED_PDF_CONTEXT_END]"
        )

        # Build verifiable per-document page summaries and passage excerpts
        doc_pages: Dict[str, set[int]] = defaultdict(set)
        doc_names: Dict[str, str] = {}
        passages: List[SourceReference] = []

        for chunk in selected:
            doc_pages[chunk.document_id].add(chunk.page_number)
            doc_names[chunk.document_id] = chunk.document_name
            excerpt = chunk.chunk_text.strip()
            if len(excerpt) > 360:
                excerpt = excerpt[:357].rstrip() + "..."
            passages.append(
                SourceReference(
                    document_id=chunk.document_id,
                    document_name=chunk.document_name,
                    page_number=chunk.page_number,
                    chunk_id=chunk.chunk_id,
                    similarity=round(chunk.similarity, 4),
                    distance=round(chunk.distance, 4),
                    excerpt=excerpt,
                )
            )

        sources = [
            DocumentCitationSummary(
                document_id=doc_id,
                document_name=doc_names[doc_id],
                pages=sorted(pages),
            )
            for doc_id, pages in doc_pages.items()
        ]

        return BuiltContext(
            context_text=wrapped_context,
            used_chunks=selected,
            sources=sources,
            passages=passages,
            total_tokens=estimate_token_count(wrapped_context),
        )
