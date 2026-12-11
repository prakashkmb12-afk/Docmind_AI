"""Sentence-Transformers embedding service (all-MiniLM-L6-v2)."""

from __future__ import annotations

import logging
import threading
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class EmbeddingServiceError(Exception):
    """Raised when embedding model loading or inference fails."""


class EmbeddingService:
    """Generates normalized dense embeddings using Sentence Transformers."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        expected_dimension: int = 384,
        batch_size: int = 32,
    ) -> None:
        self.model_name = model_name
        self.expected_dimension = expected_dimension
        self.batch_size = batch_size
        self._model = None
        self._lock = threading.Lock()

    def _load_model(self):
        """Lazy-load SentenceTransformer model in a thread-safe manner."""
        if self._model is not None:
            return self._model

        with self._lock:
            if self._model is None:
                try:
                    from sentence_transformers import SentenceTransformer

                    logger.info("Loading embedding model: %s", self.model_name)
                    self._model = SentenceTransformer(self.model_name)
                except Exception as exc:
                    logger.exception("Failed to load embedding model %s", self.model_name)
                    raise EmbeddingServiceError(
                        f"Failed to load embedding model '{self.model_name}': {exc}"
                    ) from exc
        return self._model

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Generate normalized embeddings for a list of document chunks in batches."""
        if not texts:
            return []

        cleaned = [t.strip() for t in texts]
        if any(not t for t in cleaned):
            raise EmbeddingServiceError("Cannot embed empty chunk text.")

        model = self._load_model()
        try:
            vectors = model.encode(
                cleaned,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            arr = np.asarray(vectors, dtype=np.float32)
            self._validate_shape(arr, expected_count=len(cleaned))
            return arr.tolist()
        except EmbeddingServiceError:
            raise
        except Exception as exc:
            logger.exception("Document embedding failed")
            raise EmbeddingServiceError(f"Embedding generation failed: {exc}") from exc

    def embed_query(self, query: str) -> List[float]:
        """Generate a normalized embedding vector for a single user query."""
        cleaned = (query or "").strip()
        if not cleaned:
            raise EmbeddingServiceError("Cannot embed an empty query.")

        model = self._load_model()
        try:
            vector = model.encode(
                cleaned,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            arr = np.asarray(vector, dtype=np.float32)
            if arr.ndim == 1:
                if self.expected_dimension and arr.shape[0] != self.expected_dimension:
                    raise EmbeddingServiceError(
                        f"Unexpected embedding dimension {arr.shape[0]}, "
                        f"expected {self.expected_dimension}."
                    )
                return arr.tolist()
            self._validate_shape(arr, expected_count=1)
            return arr[0].tolist()
        except EmbeddingServiceError:
            raise
        except Exception as exc:
            logger.exception("Query embedding failed")
            raise EmbeddingServiceError(f"Query embedding failed: {exc}") from exc

    def _validate_shape(self, arr: np.ndarray, expected_count: int) -> None:
        """Ensure output matrix matches expected batch count and vector dimension."""
        if arr.ndim != 2 or arr.shape[0] != expected_count:
            raise EmbeddingServiceError(
                f"Unexpected embedding output shape {arr.shape} for {expected_count} inputs."
            )
        if self.expected_dimension and arr.shape[1] != self.expected_dimension:
            raise EmbeddingServiceError(
                f"Embedding dimension mismatch: got {arr.shape[1]}, "
                f"expected {self.expected_dimension}."
            )
