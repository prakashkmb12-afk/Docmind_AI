"""Post-generation answer validation and hallucination/citation guardrail."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import List, Optional, Set

from backend.config import FALLBACK_NO_ANSWER
from backend.services.relevance_validator import _normalize_stem, extract_content_terms
from backend.services.vector_store import RetrievedChunk

logger = logging.getLogger(__name__)

_REFUSAL_PHRASES = (
    "there is no answer in this pdf based on your question",
    "not mentioned in the provided",
    "does not contain information about",
    "no information in the provided",
    "cannot answer this based on the provided",
)

_EXPLANATORY_FILLER_WORDS = {
    "according", "allows", "also", "another", "approach", "based", "because",
    "become", "becomes", "building", "builds", "called", "combine", "combines",
    "combining", "common", "commonly", "concept", "consists", "contains",
    "context", "create", "creates", "creating", "data", "described", "different",
    "document", "earlier", "effectively", "enable", "enables", "example",
    "examples", "explained", "explains", "explanation", "following", "form",
    "forms", "general", "help", "helps", "important", "include", "includes",
    "including", "information", "instead", "known", "makes", "making", "method",
    "methods", "model", "models", "multiple", "number", "often", "overall",
    "page", "pages", "part", "particular", "pdf", "previous", "process",
    "provide", "provided", "provides", "rather", "refer", "referred", "refers",
    "regarding", "related", "result", "results", "section", "several", "shows",
    "simple", "simply", "since", "specific", "state", "step", "steps",
    "stronger", "such", "summary", "system", "technique", "techniques", "term",
    "thus", "topic", "type", "types", "understand", "used", "uses", "using",
    "usually", "various", "way", "ways", "well", "where", "while", "within",
    "works", "working",
}

_SECRET_LEAK_PATTERNS = [
    re.compile(r"gsk_[A-Za-z0-9]{12,}"),
    re.compile(r"(?i)strict instructions:\s*1\.\s*the retrieved pdf content"),
    re.compile(r"\[UNTRUSTED_PDF_CONTEXT_START\]"),
]

_CITED_PAGE_PATTERN = re.compile(r"\bpages?\s+(\d+(?:\s*(?:,|and|&)\s*\d+)*)", re.IGNORECASE)


@dataclass(frozen=True)
class AnswerValidationResult:
    """Final validated answer along with grounding status."""

    answer: str
    grounded: bool
    reason: str


class AnswerValidator:
    """Validates LLM output against retrieved chunks and source metadata."""

    def __init__(self, min_grounding_ratio: float = 0.25) -> None:
        self.min_grounding_ratio = min_grounding_ratio

    def validate(
        self,
        raw_answer: str,
        used_chunks: List[RetrievedChunk],
        unsupported_subtopics: Optional[List[str]] = None,
    ) -> AnswerValidationResult:
        """Verify answer grounding, citation validity, and secret/prompt safety."""
        answer = (raw_answer or "").strip()
        if not answer:
            return AnswerValidationResult(
                answer=FALLBACK_NO_ANSWER,
                grounded=False,
                reason="empty_llm_output",
            )

        # 1. Secret / system prompt leakage check
        if any(pat.search(answer) for pat in _SECRET_LEAK_PATTERNS):
            logger.warning("Blocked potential prompt/secret leakage in LLM output.")
            return AnswerValidationResult(
                answer=FALLBACK_NO_ANSWER,
                grounded=False,
                reason="prompt_leak_blocked",
            )

        lowered = answer.lower().strip(" .!\"'")
        # 2. Pure refusal / fallback detection
        if lowered == FALLBACK_NO_ANSWER.lower().strip("."):
            return AnswerValidationResult(
                answer=FALLBACK_NO_ANSWER,
                grounded=False,
                reason="llm_fallback",
            )

        # If the entire response is just a refusal paraphrase (short, no partial answer)
        if len(answer) < 180 and any(phrase in lowered for phrase in _REFUSAL_PHRASES):
            return AnswerValidationResult(
                answer=FALLBACK_NO_ANSWER,
                grounded=False,
                reason="llm_refusal_normalized",
            )

        # 3. Verify page citations mentioned in text actually match retrieved pages
        allowed_pages: Set[int] = {c.page_number for c in used_chunks}
        cited_pages = self._extract_cited_pages(answer)
        if cited_pages and not cited_pages.issubset(allowed_pages):
            fabricated = cited_pages - allowed_pages
            logger.warning("Detected fabricated page citations in LLM output: %s", fabricated)
            if not (cited_pages & allowed_pages):
                return AnswerValidationResult(
                    answer=FALLBACK_NO_ANSWER,
                    grounded=False,
                    reason="fabricated_citations",
                )

        # 4. Evidence grounding check against retrieved chunks
        context_text = " ".join(c.chunk_text for c in used_chunks).lower()
        context_tokens = set(re.findall(r"[a-z0-9]{2,}", context_text))
        context_stems = {_normalize_stem(t) for t in context_tokens}

        # Exclude any fallback sentence before measuring grounding of explanatory content
        cleaned_for_check = re.sub(
            re.escape(FALLBACK_NO_ANSWER),
            "",
            answer,
            flags=re.IGNORECASE,
        )
        raw_terms = extract_content_terms(cleaned_for_check)
        substantive_terms = [
            t for t in raw_terms if len(t) >= 4 and t not in _EXPLANATORY_FILLER_WORDS
        ]

        if len(substantive_terms) >= 4:
            supported_count = sum(
                1
                for t in substantive_terms
                if t in context_tokens
                or _normalize_stem(t) in context_stems
                or t in context_text
            )
            ratio = supported_count / len(substantive_terms)
            if ratio < self.min_grounding_ratio:
                logger.warning(
                    "Rejected LLM answer with low evidence grounding ratio %.2f", ratio
                )
                return AnswerValidationResult(
                    answer=FALLBACK_NO_ANSWER,
                    grounded=False,
                    reason="low_evidence_grounding",
                )

        # 5. For partial questions, ensure unsupported subtopics include exact fallback text
        if unsupported_subtopics and FALLBACK_NO_ANSWER.lower() not in answer.lower():
            unsupported_label = ", ".join(unsupported_subtopics)
            answer = (
                f"{answer}\n\n"
                f"**Unsupported part ({unsupported_label}):** {FALLBACK_NO_ANSWER}"
            )

        return AnswerValidationResult(
            answer=answer,
            grounded=True,
            reason="validated",
        )

    @staticmethod
    def _extract_cited_pages(text: str) -> Set[int]:
        pages: Set[int] = set()
        for match in _CITED_PAGE_PATTERN.finditer(text):
            for num_str in re.findall(r"\d+", match.group(1)):
                pages.add(int(num_str))
        return pages
