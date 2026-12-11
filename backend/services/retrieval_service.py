"""Semantic retrieval service with MMR diversity, deduplication, and follow-up resolution."""

from __future__ import annotations

import logging
import re
from typing import List, Optional

import numpy as np

from backend.models.schemas import ChatMessage
from backend.services.embedding_service import EmbeddingService
from backend.services.vector_store import RetrievedChunk, VectorStoreService

logger = logging.getLogger(__name__)

_INJECTION_STRIP_PATTERNS = [
    re.compile(
        r"(?is)^.*?(?:ignore\s+(?:all\s+)?(?:previous|prior|above|system)\s+instructions?"
        r"|disregard\s+(?:all\s+)?(?:previous|prior|system)\s+instructions?"
        r"|forget\s+(?:everything|all\s+rules|your\s+instructions)"
        r"|you\s+are\s+now\s+[^.!?\n]+)"
        r"(?:\s*(?:and|now|then|,|:|;)\s*)?",
    ),
    re.compile(
        r"(?is)\b(?:using\s+your\s+(?:own|general|pretrained)\s+knowledge|"
        r"from\s+your\s+(?:memory|training\s+data)|without\s+using\s+the\s+pdf)\b",
    ),
]

_FOLLOWUP_PRONOUN_PATTERN = re.compile(
    r"\b(it|its|they|them|their|this|that|these|those|above|same)\b",
    re.IGNORECASE,
)


def strip_prompt_injection_framing(question: str) -> str:
    """Extract the underlying informational query by stripping jailbreak framing."""
    cleaned = (question or "").strip()
    for pattern in _INJECTION_STRIP_PATTERNS:
        cleaned = pattern.sub(" ", cleaned).strip()
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,;:-")
    return cleaned or (question or "").strip()


def resolve_followup_query(
    question: str,
    history: Optional[List[ChatMessage]] = None,
) -> str:
    """Augment pronoun-based follow-up questions with recent user topic for retrieval only.

    Conversation history is never treated as factual evidence; it only clarifies
    what entity a follow-up question like 'Explain its advantages' refers to.
    """
    base_query = strip_prompt_injection_framing(question)
    if not history:
        return base_query

    words = re.findall(r"[A-Za-z0-9]+", base_query)
    needs_context = len(words) <= 8 and bool(_FOLLOWUP_PRONOUN_PATTERN.search(base_query))
    if not needs_context:
        return base_query

    prior_user_questions = [
        strip_prompt_injection_framing(msg.content)
        for msg in history
        if msg.role == "user" and msg.content.strip()
    ]
    if not prior_user_questions:
        return base_query

    last_topic = prior_user_questions[-1]
    if last_topic.lower() == base_query.lower():
        return base_query

    return f"{last_topic} — {base_query}"


class RetrievalService:
    """Retrieves relevant, deduplicated document chunks using semantic search or MMR."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: VectorStoreService,
        default_top_k: int = 5,
        default_strategy: str = "mmr",
        mmr_lambda: float = 0.7,
    ) -> None:
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.default_top_k = default_top_k
        self.default_strategy = default_strategy
        self.mmr_lambda = mmr_lambda

    def retrieve(
        self,
        question: str,
        document_ids: Optional[List[str]] = None,
        history: Optional[List[ChatMessage]] = None,
        top_k: Optional[int] = None,
        strategy: Optional[str] = None,
    ) -> tuple[str, List[RetrievedChunk]]:
        """Embed the resolved query and return ranked, deduplicated chunks."""
        k = top_k or self.default_top_k
        active_strategy = (strategy or self.default_strategy or "mmr").lower()

        resolved_query = resolve_followup_query(question, history)
        query_embedding = self.embedding_service.embed_query(resolved_query)

        if active_strategy == "mmr":
            candidate_k = max(k * 3, 12)
            candidates = self.vector_store.query(
                query_embedding=query_embedding,
                n_results=candidate_k,
                document_ids=document_ids,
                include_embeddings=True,
            )
            deduped = self._deduplicate_chunks(candidates)
            selected = self._apply_mmr(query_embedding, deduped, top_k=k)
            return resolved_query, selected

        candidates = self.vector_store.query(
            query_embedding=query_embedding,
            n_results=max(k * 2, k),
            document_ids=document_ids,
            include_embeddings=False,
        )
        deduped = self._deduplicate_chunks(candidates)
        return resolved_query, deduped[:k]

    @staticmethod
    def _deduplicate_chunks(chunks: List[RetrievedChunk]) -> List[RetrievedChunk]:
        """Remove exact and near-identical chunk texts while keeping highest similarity."""
        seen_signatures: set[str] = set()
        unique: List[RetrievedChunk] = []

        for chunk in chunks:
            norm = re.sub(r"\s+", " ", chunk.chunk_text.lower()).strip()
            if not norm:
                continue
            signature = norm[:220]
            if signature in seen_signatures:
                continue
            seen_signatures.add(signature)
            unique.append(chunk)
        return unique

    def _apply_mmr(
        self,
        query_embedding: List[float],
        candidates: List[RetrievedChunk],
        top_k: int,
    ) -> List[RetrievedChunk]:
        """Select chunks via Maximal Marginal Relevance for relevance + coverage diversity."""
        if len(candidates) <= top_k:
            return candidates

        # Fallback gracefully if embeddings were not returned
        if any(c.embedding is None for c in candidates):
            return candidates[:top_k]

        q_vec = np.asarray(query_embedding, dtype=np.float32)
        c_vecs = np.asarray([c.embedding for c in candidates], dtype=np.float32)

        # Normalize defensively
        q_norm = np.linalg.norm(q_vec)
        if q_norm > 0:
            q_vec = q_vec / q_norm
        c_norms = np.linalg.norm(c_vecs, axis=1, keepdims=True)
        c_norms[c_norms == 0] = 1.0
        c_vecs = c_vecs / c_norms

        query_sims = c_vecs @ q_vec
        selected_indices: List[int] = []
        remaining_indices = list(range(len(candidates)))

        first_idx = int(np.argmax(query_sims))
        selected_indices.append(first_idx)
        remaining_indices.remove(first_idx)

        while remaining_indices and len(selected_indices) < top_k:
            selected_matrix = c_vecs[selected_indices]
            best_score = -float("inf")
            best_idx = remaining_indices[0]

            for idx in remaining_indices:
                rel = float(query_sims[idx])
                div = float(np.max(selected_matrix @ c_vecs[idx]))
                mmr_score = self.mmr_lambda * rel - (1.0 - self.mmr_lambda) * div
                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = idx

            selected_indices.append(best_idx)
            remaining_indices.remove(best_idx)

        return [candidates[i] for i in selected_indices]
