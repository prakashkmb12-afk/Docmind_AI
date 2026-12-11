"""Persistent ChromaDB vector store and document registry service."""

from __future__ import annotations

import json
import logging
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings

from backend.models.schemas import DocumentMetadata
from backend.services.text_chunker import DocumentChunk

logger = logging.getLogger(__name__)


class VectorStoreError(Exception):
    """Raised when ChromaDB or document registry operations fail."""


@dataclass(frozen=True)
class RetrievedChunk:
    """A single chunk returned from ChromaDB with normalized similarity score."""

    chunk_id: str
    document_id: str
    document_name: str
    page_number: int
    chunk_text: str
    distance: float
    similarity: float
    embedding: Optional[List[float]] = None


class VectorStoreService:
    """Manages persistent ChromaDB storage and document-level lifecycle."""

    def __init__(
        self,
        chroma_db_dir: Path,
        registry_path: Path,
        upload_dir: Path,
        collection_name: str = "documind_pdfs",
    ) -> None:
        self.chroma_db_dir = Path(chroma_db_dir)
        self.registry_path = Path(registry_path)
        self.upload_dir = Path(upload_dir)
        self.collection_name = collection_name
        self._lock = threading.Lock()

        self.chroma_db_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            self._client = chromadb.PersistentClient(
                path=str(self.chroma_db_dir),
                settings=ChromaSettings(anonymized_telemetry=False),
            )
            # Cosine space: ChromaDB returns cosine_distance = 1 - cosine_similarity
            # (smaller distance => higher semantic similarity).
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as exc:
            logger.exception("Failed to initialize ChromaDB at %s", self.chroma_db_dir)
            raise VectorStoreError(
                f"Could not connect to ChromaDB vector database: {exc}"
            ) from exc

        if not self.registry_path.exists():
            self._write_registry({})

    def _read_registry(self) -> Dict[str, dict]:
        if not self.registry_path.exists():
            return {}
        try:
            data = json.loads(self.registry_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception as exc:
            logger.warning("Failed reading registry, resetting empty view: %s", exc)
            return {}

    def _write_registry(self, registry: Dict[str, dict]) -> None:
        tmp_path = self.registry_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")
        tmp_path.replace(self.registry_path)

    def get_document_by_hash(self, file_hash: str) -> Optional[DocumentMetadata]:
        """Return existing DocumentMetadata if an identical PDF hash was already indexed."""
        with self._lock:
            registry = self._read_registry()
            for item in registry.values():
                if item.get("file_hash") == file_hash:
                    return DocumentMetadata(**item)
        return None

    def get_document(self, document_id: str) -> Optional[DocumentMetadata]:
        """Return metadata for a single document_id if present."""
        with self._lock:
            registry = self._read_registry()
            item = registry.get(document_id)
            return DocumentMetadata(**item) if item else None

    def list_documents(self) -> List[DocumentMetadata]:
        """List all indexed documents ordered by upload timestamp descending."""
        with self._lock:
            registry = self._read_registry()
            docs = [DocumentMetadata(**item) for item in registry.values()]
        docs.sort(key=lambda d: d.uploaded_at, reverse=True)
        return docs

    def add_document(
        self,
        doc_meta: DocumentMetadata,
        chunks: List[DocumentChunk],
        embeddings: List[List[float]],
    ) -> None:
        """Persist document chunks, embeddings, and metadata in ChromaDB."""
        if len(chunks) != len(embeddings):
            raise VectorStoreError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})."
            )
        if not chunks:
            raise VectorStoreError("Cannot store a document with zero chunks.")

        ids = [c.chunk_id for c in chunks]
        documents = [c.chunk_text for c in chunks]
        metadatas = [c.to_metadata() for c in chunks]

        # Deduplicate chunk IDs defensively
        if len(set(ids)) != len(ids):
            raise VectorStoreError("Duplicate chunk IDs detected during storage.")

        try:
            batch_size = 250
            for start in range(0, len(chunks), batch_size):
                end = start + batch_size
                self._collection.upsert(
                    ids=ids[start:end],
                    documents=documents[start:end],
                    embeddings=embeddings[start:end],
                    metadatas=metadatas[start:end],
                )

            with self._lock:
                registry = self._read_registry()
                registry[doc_meta.document_id] = doc_meta.model_dump()
                self._write_registry(registry)
        except Exception as exc:
            logger.exception("Failed storing vectors for document %s", doc_meta.document_id)
            # Clean up partial inserts if storage failed mid-way
            try:
                self._collection.delete(where={"document_id": doc_meta.document_id})
            except Exception:
                pass
            raise VectorStoreError(f"Failed to store document vectors: {exc}") from exc

    def count_vectors(self, document_ids: Optional[List[str]] = None) -> int:
        """Return vector count globally or scoped to specific document IDs."""
        try:
            if not document_ids:
                return int(self._collection.count())
            where_filter = self._build_where_filter(document_ids)
            res = self._collection.get(where=where_filter, include=[])
            return len(res.get("ids", []))
        except Exception as exc:
            logger.exception("Failed counting vectors")
            raise VectorStoreError(f"Vector store count failed: {exc}") from exc

    def query(
        self,
        query_embedding: List[float],
        n_results: int = 5,
        document_ids: Optional[List[str]] = None,
        include_embeddings: bool = False,
    ) -> List[RetrievedChunk]:
        """Search ChromaDB using cosine distance and convert distances to similarity scores."""
        available = self.count_vectors(document_ids)
        if available == 0:
            return []

        k = min(max(1, n_results), available)
        where_filter = self._build_where_filter(document_ids)
        includes = ["documents", "metadatas", "distances"]
        if include_embeddings:
            includes.append("embeddings")

        try:
            raw = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=k,
                where=where_filter,
                include=includes,
            )
        except Exception as exc:
            logger.exception("ChromaDB query failed")
            raise VectorStoreError(f"Vector search failed: {exc}") from exc

        ids_row = (raw.get("ids") or [[]])[0]
        docs_row = (raw.get("documents") or [[]])[0]
        metas_row = (raw.get("metadatas") or [[]])[0]
        dists_row = (raw.get("distances") or [[]])[0]
        embs_row = (raw.get("embeddings") or [[]])[0] if include_embeddings else [None] * len(ids_row)

        results: List[RetrievedChunk] = []
        for idx, chunk_id in enumerate(ids_row):
            meta = metas_row[idx] or {}
            dist = float(dists_row[idx])
            # Cosine distance = 1 - cosine_similarity -> similarity in [0, 1]
            similarity = max(0.0, min(1.0, 1.0 - dist))
            emb = list(embs_row[idx]) if include_embeddings and embs_row[idx] is not None else None
            results.append(
                RetrievedChunk(
                    chunk_id=str(meta.get("chunk_id") or chunk_id),
                    document_id=str(meta.get("document_id", "")),
                    document_name=str(meta.get("document_name", "Unknown.pdf")),
                    page_number=int(meta.get("page_number", 0)),
                    chunk_text=str(docs_row[idx] or meta.get("chunk_text", "")),
                    distance=dist,
                    similarity=similarity,
                    embedding=emb,
                )
            )

        return results

    def get_overview_chunks(
        self,
        document_ids: Optional[List[str]] = None,
        max_chunks: int = 8,
    ) -> List[RetrievedChunk]:
        """Fetch early intro/TOC chunks from each scoped document for summary queries."""
        where_filter = self._build_where_filter(document_ids)
        try:
            raw = self._collection.get(
                where=where_filter,
                include=["documents", "metadatas"],
            )
        except Exception as exc:
            logger.exception("ChromaDB overview fetch failed")
            raise VectorStoreError(f"Overview retrieval failed: {exc}") from exc

        ids = raw.get("ids") or []
        docs = raw.get("documents") or []
        metas = raw.get("metadatas") or []
        if not ids:
            return []

        by_doc: Dict[str, List[tuple]] = {}
        for cid, text, meta in zip(ids, docs, metas):
            meta = meta or {}
            doc_id = str(meta.get("document_id", ""))
            by_doc.setdefault(doc_id, []).append((cid, text, meta))

        for doc_records in by_doc.values():
            doc_records.sort(
                key=lambda item: (
                    int((item[2] or {}).get("page_number", 0)),
                    int((item[2] or {}).get("chunk_index", 0)),
                )
            )

        selected_records: List[tuple] = []
        per_doc_quota = max(2, max_chunks // max(1, len(by_doc)))
        for doc_records in by_doc.values():
            # Take intro/TOC chunks plus a mid-document chunk per PDF
            chosen = doc_records[: min(per_doc_quota, len(doc_records))]
            if len(doc_records) > per_doc_quota and len(chosen) < per_doc_quota + 1:
                mid_idx = len(doc_records) // 2
                if doc_records[mid_idx] not in chosen:
                    chosen.append(doc_records[mid_idx])
            selected_records.extend(chosen)

        selected_records = selected_records[:max_chunks]

        results: List[RetrievedChunk] = []
        for cid, text, meta in selected_records:
            meta = meta or {}
            results.append(
                RetrievedChunk(
                    chunk_id=str(meta.get("chunk_id") or cid),
                    document_id=str(meta.get("document_id", "")),
                    document_name=str(meta.get("document_name", "Unknown.pdf")),
                    page_number=int(meta.get("page_number", 0)),
                    chunk_text=str(text or meta.get("chunk_text", "")),
                    distance=0.25,
                    similarity=0.75,
                )
            )
        return results

    def lexical_search(
        self,
        terms: List[str],
        document_ids: Optional[List[str]] = None,
        limit: int = 5,
    ) -> List[RetrievedChunk]:
        """Fallback exact/stem term search inside scoped documents for sparse headings/lists."""
        cleaned_terms = [t.lower() for t in terms if len(t) >= 3]
        if not cleaned_terms:
            return []

        where_filter = self._build_where_filter(document_ids)
        try:
            raw = self._collection.get(
                where=where_filter,
                include=["documents", "metadatas"],
            )
        except Exception as exc:
            logger.exception("ChromaDB lexical search failed")
            raise VectorStoreError(f"Lexical search failed: {exc}") from exc

        ids = raw.get("ids") or []
        docs = raw.get("documents") or []
        metas = raw.get("metadatas") or []

        def _stem(tok: str) -> str:
            for suf in ("ings", "ing", "tion", "ions", "ies", "ied", "ed", "es", "s"):
                if len(tok) > len(suf) + 3 and tok.endswith(suf):
                    return tok[: -len(suf)]
            return tok

        query_stems = [_stem(t) for t in cleaned_terms]
        scored: List[tuple[float, RetrievedChunk]] = []

        for cid, text, meta in zip(ids, docs, metas):
            meta = meta or {}
            chunk_str = str(text or meta.get("chunk_text", ""))
            lowered = chunk_str.lower()
            tokens = re.findall(r"[a-z0-9]{2,}", lowered)
            if len(tokens) < 8:
                continue
            token_set = set(tokens)
            stem_set = {_stem(t) for t in token_set}

            matched_terms = 0
            total_hits = 0
            for term, q_stem in zip(cleaned_terms, query_stems):
                if term in token_set or q_stem in stem_set:
                    matched_terms += 1
                    total_hits += sum(1 for tok in tokens if tok == term or _stem(tok) == q_stem)

            if matched_terms == 0:
                continue

            coverage = matched_terms / len(cleaned_terms)
            # Require majority coverage so multi-term out-of-scope queries never false-trigger
            if len(cleaned_terms) >= 2 and coverage < 0.6:
                continue

            freq_bonus = min(0.20, 0.05 * total_hits)
            hybrid_sim = min(0.75, 0.35 + 0.25 * coverage + freq_bonus)
            scored.append(
                (
                    hybrid_sim + 0.01 * total_hits,
                    RetrievedChunk(
                        chunk_id=str(meta.get("chunk_id") or cid),
                        document_id=str(meta.get("document_id", "")),
                        document_name=str(meta.get("document_name", "Unknown.pdf")),
                        page_number=int(meta.get("page_number", 0)),
                        chunk_text=chunk_str,
                        distance=round(1.0 - hybrid_sim, 4),
                        similarity=round(hybrid_sim, 4),
                    ),
                )
            )

        scored.sort(key=lambda item: item[0], reverse=True)
        return [item[1] for item in scored[:limit]]

    def delete_document(self, document_id: str) -> tuple[str, int]:
        """Delete a document's vectors from ChromaDB, uploaded file, and registry."""
        with self._lock:
            registry = self._read_registry()
            doc_entry = registry.get(document_id)
            if not doc_entry:
                raise KeyError(f"Document '{document_id}' not found.")
            doc_name = doc_entry.get("document_name", "Unknown.pdf")

        try:
            existing = self._collection.get(
                where={"document_id": document_id},
                include=[],
            )
            deleted_count = len(existing.get("ids", []))
            if deleted_count > 0:
                self._collection.delete(where={"document_id": document_id})
        except Exception as exc:
            logger.exception("Failed deleting vectors for document %s", document_id)
            raise VectorStoreError(f"Failed to delete document vectors: {exc}") from exc

        # Remove stored PDF file if present
        pdf_path = self.upload_dir / f"{document_id}_{doc_name}"
        if pdf_path.exists():
            try:
                pdf_path.unlink()
            except Exception as exc:
                logger.warning("Could not delete file %s: %s", pdf_path, exc)

        with self._lock:
            registry = self._read_registry()
            registry.pop(document_id, None)
            self._write_registry(registry)

        return doc_name, deleted_count

    @staticmethod
    def _build_where_filter(document_ids: Optional[List[str]]) -> Optional[dict]:
        if not document_ids:
            return None
        cleaned = [d for d in document_ids if d]
        if not cleaned:
            return None
        if len(cleaned) == 1:
            return {"document_id": cleaned[0]}
        return {"document_id": {"$in": cleaned}}
