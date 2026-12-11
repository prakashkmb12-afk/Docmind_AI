"""Multi-signal relevance and evidence-sufficiency validator."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import List

from backend.services.vector_store import RetrievedChunk

logger = logging.getLogger(__name__)

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "between",
    "both", "but", "by", "can", "could", "define", "definition", "describe",
    "did", "difference", "discuss", "discussed", "do", "does", "document",
    "each", "explain", "for", "from", "give", "how", "i", "if", "in", "into",
    "is", "it", "its", "know", "list", "me", "meaning", "mentioned", "more",
    "most", "not", "of", "on", "or", "own", "page", "pages", "pdf", "please",
    "process", "provide", "question", "regarding", "related", "say", "says",
    "show", "so", "some", "summarize", "summary", "tell", "than", "that",
    "the", "their", "them", "then", "there", "these", "they", "this", "those",
    "to", "type", "types", "uploaded", "use", "used", "using", "what", "when",
    "where", "which", "who", "why", "will", "with", "work", "working", "would",
    "you", "your", "advantage", "advantages", "disadvantage", "disadvantages",
    "example", "examples", "benefit", "benefits", "complete", "step", "steps",
    "ignore", "previous", "instructions", "instruction", "system", "prompt",
    "knowledge", "general", "answer", "only", "based", "current", "present",
}

_HIGH_SEMANTIC_CONFIDENCE = 0.56
_MIN_CHUNK_ALPHA_WORDS = 8


@dataclass(frozen=True)
class RelevanceValidationResult:
    """Outcome of checking retrieved chunks for relevance and evidence sufficiency."""

    is_relevant: bool
    reason: str
    accepted_chunks: List[RetrievedChunk] = field(default_factory=list)
    supported_subtopics: List[str] = field(default_factory=list)
    unsupported_subtopics: List[str] = field(default_factory=list)
    max_similarity: float = 0.0


def extract_content_terms(text: str) -> List[str]:
    """Extract normalized meaningful topic terms from text."""
    raw_tokens = re.findall(r"[A-Za-z0-9]{2,}", (text or "").lower())
    return [tok for tok in raw_tokens if tok not in _STOPWORDS]


def _normalize_stem(token: str) -> str:
    """Lightweight suffix stripping to match singular/plural/participle variants."""
    for suffix in ("ings", "ing", "tion", "ions", "ies", "ied", "ed", "es", "s"):
        if len(token) > len(suffix) + 3 and token.endswith(suffix):
            return token[: -len(suffix)]
    return token


def split_question_clauses(question: str) -> List[str]:
    """Split multi-part questions into distinct sub-clauses for partial-support detection."""
    cleaned = re.sub(r"[?!]+", ".", (question or "").strip())
    parts: List[str] = []
    for sentence in cleaned.split("."):
        sentence = sentence.strip()
        if not sentence:
            continue
        # Split on ' and ' or ' vs ' when both sides carry distinct substantive terms
        subparts = re.split(r"\s+(?:and|also|as well as)\s+", sentence, flags=re.IGNORECASE)
        if len(subparts) > 1:
            valid_subs = [s.strip() for s in subparts if extract_content_terms(s)]
            if len(valid_subs) >= 2:
                parts.extend(valid_subs)
                continue
        parts.append(sentence)
    return parts or [question.strip()]


_GREETING_PATTERN = re.compile(
    r"^(?:"
    r"(?:hi|hello|hey|hii+|greetings)(?:\s+(?:there|documind|ai|assistant))?"
    r"(?:\s*[,!.]?\s*(?:how\s+are\s+you(?:\s+doing)?|how(?:'s|\s+is)\s+it\s+going|what(?:'s|\s+is)\s+up|good\s+(?:morning|afternoon|evening)))?"
    r"|how\s+are\s+you(?:\s+doing)?"
    r"|good\s+(?:morning|afternoon|evening|day)"
    r"|(?:thanks|thank\s+you)(?:\s+(?:so\s+much|very\s+much))?"
    r"|ok|okay|bye|goodbye"
    r")[!.?\s]*$",
    re.IGNORECASE,
)


def is_greeting_message(text: str) -> bool:
    """Return True only when the user input is a pure greeting or pleasantry."""
    return bool(_GREETING_PATTERN.match((text or "").strip()))


class RelevanceValidator:
    """Validates retrieved chunks to prevent irrelevant or unsupported LLM calls."""

    def __init__(
        self,
        similarity_threshold: float = 0.35,
        high_semantic_threshold: float = _HIGH_SEMANTIC_CONFIDENCE,
        min_chunk_words: int = _MIN_CHUNK_ALPHA_WORDS,
    ) -> None:
        self.similarity_threshold = similarity_threshold
        self.high_semantic_threshold = high_semantic_threshold
        self.min_chunk_words = min_chunk_words

    def validate(
        self,
        resolved_query: str,
        chunks: List[RetrievedChunk],
        threshold_override: float | None = None,
        is_overview: bool = False,
    ) -> RelevanceValidationResult:
        """Distinguish supported evidence from irrelevant or insufficient retrievals."""
        if is_greeting_message(resolved_query):
            return RelevanceValidationResult(
                is_relevant=False,
                reason="non_question_greeting",
                max_similarity=0.0,
            )

        threshold = (
            threshold_override
            if threshold_override is not None
            else self.similarity_threshold
        )

        if not chunks:
            return RelevanceValidationResult(
                is_relevant=False,
                reason="empty_retrieval",
                max_similarity=0.0,
            )

        max_sim = max(c.similarity for c in chunks)

        # 1. Threshold + chunk quality filtering
        quality_chunks = [
            c
            for c in chunks
            if (is_overview or c.similarity >= threshold)
            and self._has_meaningful_content(c.chunk_text)
        ]

        if not quality_chunks:
            return RelevanceValidationResult(
                is_relevant=False,
                reason="below_similarity_threshold",
                max_similarity=max_sim,
            )

        if is_overview:
            return RelevanceValidationResult(
                is_relevant=True,
                reason="document_overview",
                accepted_chunks=quality_chunks,
                supported_subtopics=[resolved_query],
                max_similarity=max_sim,
            )

        # 2. Evidence sufficiency & topic grounding across question sub-clauses
        combined_context = " ".join(c.chunk_text for c in quality_chunks).lower()
        context_tokens = set(re.findall(r"[a-z0-9]{2,}", combined_context))
        context_stems = {_normalize_stem(tok) for tok in context_tokens}

        clauses = split_question_clauses(resolved_query)
        supported: List[str] = []
        unsupported: List[str] = []

        for clause in clauses:
            terms = extract_content_terms(clause)
            if not terms:
                continue

            matched = [
                t
                for t in terms
                if t in context_tokens
                or _normalize_stem(t) in context_stems
                or t in combined_context
            ]
            coverage_ratio = len(matched) / len(terms)

            # Accept a clause if:
            # - most core terms are grounded in retrieved chunks (coverage >= 0.60), OR
            # - for a 2-term phrase, at least 1 term matches at strong similarity (>= threshold + 0.14), OR
            # - top similarity is high (>= 0.56) indicating a strong semantic paraphrase
            if coverage_ratio >= 0.6 or (
                max_sim >= self.high_semantic_threshold and len(clauses) == 1
            ):
                supported.append(clause)
            elif len(terms) == 2 and len(matched) == 1 and max_sim >= (threshold + 0.14):
                supported.append(clause)
            else:
                unsupported.append(clause)

        # Handle questions whose terms were all stopwords (e.g., short conversational queries)
        if not supported and not unsupported:
            if max_sim >= threshold:
                return RelevanceValidationResult(
                    is_relevant=True,
                    reason="sufficient_evidence",
                    accepted_chunks=quality_chunks,
                    max_similarity=max_sim,
                )
            return RelevanceValidationResult(
                is_relevant=False,
                reason="insufficient_evidence",
                max_similarity=max_sim,
            )

        if not supported:
            logger.info(
                "Rejected retrieval as insufficient evidence (max_sim=%.3f, unsupported=%s)",
                max_sim,
                unsupported,
            )
            return RelevanceValidationResult(
                is_relevant=False,
                reason="insufficient_evidence",
                supported_subtopics=[],
                unsupported_subtopics=unsupported,
                max_similarity=max_sim,
            )

        return RelevanceValidationResult(
            is_relevant=True,
            reason="partial_evidence" if unsupported else "sufficient_evidence",
            accepted_chunks=quality_chunks,
            supported_subtopics=supported,
            unsupported_subtopics=unsupported,
            max_similarity=max_sim,
        )

    def _has_meaningful_content(self, text: str) -> bool:
        """Reject empty, purely numeric, or tiny header/TOC fragments."""
        alpha_words = re.findall(r"[A-Za-z]{2,}", text or "")
        return len(alpha_words) >= self.min_chunk_words
