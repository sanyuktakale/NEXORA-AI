"""Persistent ChromaDB vector storage manager for NEXORA AI (Cycle 8)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Final

from database.sqlite_manager import DocumentRecord
from utils.helpers import ensure_directory, get_logger

LOGGER = get_logger("nexora.database.vector_store")

DEFAULT_COLLECTION_NAME: Final[str] = "nexora_documents"


class VectorStoreError(Exception):
    """Raised when ChromaDB initialization, persistence, or vector operations fail."""


@dataclass(frozen=True)
class StoredVectorRecord:
    """Metadata and optional embedding loaded from the ChromaDB collection."""

    chunk_id: str
    document_id: int
    document_uid: str
    workspace_id: int
    page_number: int
    chunk_index: int
    filename: str
    source_hash: str
    text: str
    char_count: int
    embedding_model: str
    embedding_dimension: int
    embedding: list[float] | None = None
    user_id: int | None = None


@dataclass(frozen=True)
class RetrievedChunk:
    """Ranked chunk returned from ChromaDB vector similarity search."""

    chunk_id: str
    document_id: int
    document_uid: str
    workspace_id: int
    page_number: int
    chunk_index: int
    filename: str
    source_hash: str
    text: str
    char_count: int
    embedding_model: str
    embedding_dimension: int
    distance: float
    similarity_score: float
    user_id: int | None = None


def _coerce_chunk_tuple(
    chunk: Any,
) -> tuple[str, int, str, int, int, int, str, int, str, str]:
    """Extract required chunk fields cleanly without coupling `database/` to `services/`."""
    required_attrs = (
        "chunk_id",
        "document_id",
        "document_uid",
        "workspace_id",
        "page_number",
        "chunk_index",
        "text",
        "char_count",
        "filename",
        "source_hash",
    )
    missing = [attr for attr in required_attrs if not hasattr(chunk, attr)]
    if missing:
        raise VectorStoreError(
            f"Chunk payload is missing required attribute(s): {', '.join(missing)}."
        )
    chunk_id = str(chunk.chunk_id).strip()
    document_uid = str(chunk.document_uid).strip()
    text = str(chunk.text)
    if not chunk_id or not document_uid or not text.strip():
        raise VectorStoreError("Chunk ID, document UID, and non-empty text are required.")
    return (
        chunk_id,
        int(chunk.document_id),
        document_uid,
        int(chunk.workspace_id),
        int(chunk.page_number),
        int(chunk.chunk_index),
        text,
        int(chunk.char_count),
        str(chunk.filename),
        str(chunk.source_hash),
    )


class VectorStoreManager:
    """Manages local persistent ChromaDB collections for embedded document chunks."""

    def __init__(
        self,
        persist_directory: Path,
        collection_name: str = DEFAULT_COLLECTION_NAME,
    ) -> None:
        if not isinstance(collection_name, str) or not collection_name.strip():
            raise VectorStoreError("ChromaDB collection_name must be a non-empty string.")
        self.persist_directory = Path(persist_directory)
        self.collection_name = collection_name.strip()
        self._client: Any | None = None
        self._collection: Any | None = None

    def _get_collection(self) -> Any:
        """Lazily initialize `chromadb.PersistentClient` and return the collection."""
        if self._collection is not None:
            return self._collection

        if self.persist_directory.exists() and not self.persist_directory.is_dir():
            raise VectorStoreError(
                f"Vector store path '{self.persist_directory}' is not a directory."
            )

        try:
            import chromadb
            from chromadb.config import Settings as ChromaSettings
        except ImportError as exc:
            raise VectorStoreError(
                "chromadb is not installed. Run `python -m pip install -r requirements.txt`."
            ) from exc

        try:
            ensure_directory(self.persist_directory)
            self._client = chromadb.PersistentClient(
                path=str(self.persist_directory),
                settings=ChromaSettings(anonymized_telemetry=False),
            )
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as exc:
            self._client = None
            self._collection = None
            LOGGER.warning(
                "Failed to initialize ChromaDB at '%s' (%s).",
                self.persist_directory,
                type(exc).__name__,
            )
            raise VectorStoreError(
                f"Could not initialize local ChromaDB vector store: {exc}"
            ) from exc

        return self._collection

    def _validate_and_prepare_upsert(
        self,
        document: DocumentRecord,
        chunks: Sequence[Any],
        embeddings: Sequence[Sequence[float]],
        embedding_model: str,
    ) -> tuple[list[str], list[list[float]], list[str], list[dict[str, str | int]]]:
        if not chunks:
            raise VectorStoreError("At least one chunk is required for vector indexing.")
        if len(chunks) != len(embeddings):
            raise VectorStoreError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})."
            )
        clean_model = embedding_model.strip() if isinstance(embedding_model, str) else ""
        if not clean_model:
            raise VectorStoreError("embedding_model must be a non-empty string.")

        ids: list[str] = []
        vectors: list[list[float]] = []
        documents_text: list[str] = []
        metadatas: list[dict[str, str | int]] = []
        seen_ids: set[str] = set()
        expected_dim: int | None = None

        for chunk, raw_vec in zip(chunks, embeddings):
            (
                chunk_id,
                doc_id,
                doc_uid,
                ws_id,
                page_number,
                chunk_index,
                text,
                char_count,
                filename,
                source_hash,
            ) = _coerce_chunk_tuple(chunk)

            if doc_id != document.id or doc_uid != document.document_uid or ws_id != document.workspace_id:
                raise VectorStoreError(
                    f"Chunk '{chunk_id}' does not belong to document '{document.document_uid}'."
                )
            if chunk_id in seen_ids:
                raise VectorStoreError(
                    f"Duplicate chunk ID '{chunk_id}' detected in indexing batch."
                )
            seen_ids.add(chunk_id)

            vec = [float(value) for value in raw_vec]
            if not vec or not all(math.isfinite(value) for value in vec):
                raise VectorStoreError(
                    f"Chunk '{chunk_id}' has an empty or non-finite embedding vector."
                )
            if expected_dim is None:
                expected_dim = len(vec)
            elif len(vec) != expected_dim:
                raise VectorStoreError(
                    f"Chunk '{chunk_id}' embedding dimension ({len(vec)}) does not match batch ({expected_dim})."
                )

            ids.append(chunk_id)
            vectors.append(vec)
            documents_text.append(text)
            meta_entry: dict[str, str | int] = {
                "chunk_id": chunk_id,
                "document_id": doc_id,
                "document_uid": doc_uid,
                "workspace_id": ws_id,
                "page_number": page_number,
                "chunk_index": chunk_index,
                "filename": filename or document.filename,
                "source_hash": source_hash or document.processed_hash,
                "char_count": char_count,
                "embedding_model": clean_model,
                "embedding_dimension": len(vec),
            }
            if document.user_id is not None:
                meta_entry["user_id"] = int(document.user_id)
            metadatas.append(meta_entry)

        return ids, vectors, documents_text, metadatas

    def add_document_chunks(
        self,
        document: DocumentRecord,
        chunks: Sequence[Any],
        embeddings: Sequence[Sequence[float]],
        *,
        embedding_model: str,
    ) -> int:
        """Upsert chunk embeddings and metadata using deterministic stable IDs."""
        ids, vectors, documents_text, metadatas = self._validate_and_prepare_upsert(
            document,
            chunks,
            embeddings,
            embedding_model,
        )
        collection = self._get_collection()
        try:
            collection.upsert(
                ids=ids,
                embeddings=vectors,
                documents=documents_text,
                metadatas=metadatas,
            )
        except Exception as exc:
            LOGGER.warning(
                "ChromaDB upsert failed for document %s (%s).",
                document.document_uid,
                type(exc).__name__,
            )
            raise VectorStoreError(f"Failed to store vectors in ChromaDB: {exc}") from exc

        LOGGER.info(
            "Upserted %d vector(s) for document %s in ChromaDB.",
            len(ids),
            document.document_uid,
        )
        return len(ids)

    def replace_document_chunks(
        self,
        document: DocumentRecord,
        chunks: Sequence[Any],
        embeddings: Sequence[Sequence[float]],
        *,
        embedding_model: str,
    ) -> int:
        """Replace all stored vectors for a document after validating the new payload."""
        ids, vectors, documents_text, metadatas = self._validate_and_prepare_upsert(
            document,
            chunks,
            embeddings,
            embedding_model,
        )
        self.delete_document_vectors(
            document.workspace_id,
            document.document_uid,
            user_id=document.user_id,
        )
        collection = self._get_collection()
        try:
            collection.upsert(
                ids=ids,
                embeddings=vectors,
                documents=documents_text,
                metadatas=metadatas,
            )
        except Exception as exc:
            LOGGER.warning(
                "ChromaDB replace failed for document %s (%s).",
                document.document_uid,
                type(exc).__name__,
            )
            raise VectorStoreError(f"Failed to replace vectors in ChromaDB: {exc}") from exc

        LOGGER.info(
            "Replaced %d vector(s) for document %s in ChromaDB.",
            len(ids),
            document.document_uid,
        )
        return len(ids)

    @staticmethod
    def _document_where(
        workspace_id: int,
        document_uid: str,
        *,
        user_id: int | None = None,
    ) -> dict[str, Any]:
        clauses: list[dict[str, Any]] = [
            {"workspace_id": int(workspace_id)},
            {"document_uid": str(document_uid)},
        ]
        if user_id is not None:
            clauses.append({"user_id": int(user_id)})
        return {"$and": clauses}

    @staticmethod
    def _workspace_where(
        workspace_id: int, *, user_id: int | None = None
    ) -> dict[str, Any]:
        if user_id is None:
            return {"workspace_id": int(workspace_id)}
        return {
            "$and": [
                {"workspace_id": int(workspace_id)},
                {"user_id": int(user_id)},
            ]
        }

    def list_document_vectors(
        self,
        workspace_id: int,
        document_uid: str,
        *,
        user_id: int | None = None,
        include_embeddings: bool = False,
    ) -> list[StoredVectorRecord]:
        """List stored vector chunks and metadata for a document in deterministic order."""
        if workspace_id <= 0 or not document_uid.strip():
            raise VectorStoreError("Valid workspace_id and document_uid are required.")
        if not self.persist_directory.exists():
            return []

        collection = self._get_collection()
        include_fields = ["metadatas", "documents"]
        if include_embeddings:
            include_fields.append("embeddings")

        try:
            raw = collection.get(
                where=self._document_where(
                    workspace_id, document_uid.strip(), user_id=user_id
                ),
                include=include_fields,
            )
        except Exception as exc:
            raise VectorStoreError(f"Failed to read vectors from ChromaDB: {exc}") from exc

        ids = raw.get("ids") or []
        metadatas = raw.get("metadatas") or []
        documents_text = raw.get("documents") or []
        raw_embeddings = raw.get("embeddings") if include_embeddings else None

        records: list[StoredVectorRecord] = []
        for idx, chunk_id in enumerate(ids):
            meta = metadatas[idx] if idx < len(metadatas) and metadatas[idx] else {}
            raw_meta_uid = meta.get("user_id")
            chunk_user_id = int(raw_meta_uid) if raw_meta_uid is not None else None
            if user_id is not None and chunk_user_id != int(user_id):
                continue
            text = (
                str(documents_text[idx])
                if idx < len(documents_text) and documents_text[idx] is not None
                else ""
            )
            vector_list: list[float] | None = None
            if raw_embeddings is not None and idx < len(raw_embeddings) and raw_embeddings[idx] is not None:
                vector_list = [float(v) for v in raw_embeddings[idx]]

            dim = int(meta.get("embedding_dimension", len(vector_list) if vector_list else 0))
            records.append(
                StoredVectorRecord(
                    chunk_id=str(meta.get("chunk_id", chunk_id)),
                    document_id=int(meta.get("document_id", 0)),
                    document_uid=str(meta.get("document_uid", document_uid)),
                    workspace_id=int(meta.get("workspace_id", workspace_id)),
                    page_number=int(meta.get("page_number", 0)),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    filename=str(meta.get("filename", "")),
                    source_hash=str(meta.get("source_hash", "")),
                    text=text,
                    char_count=int(meta.get("char_count", len(text))),
                    embedding_model=str(meta.get("embedding_model", "")),
                    embedding_dimension=dim,
                    embedding=vector_list,
                    user_id=chunk_user_id,
                )
            )

        records.sort(key=lambda item: (item.page_number, item.chunk_index, item.chunk_id))
        return records

    def delete_document_vectors(
        self,
        workspace_id: int,
        document_uid: str,
        *,
        user_id: int | None = None,
    ) -> int:
        """Delete all stored vectors belonging to `document_uid` in `workspace_id`."""
        if workspace_id <= 0 or not document_uid.strip():
            raise VectorStoreError("Valid workspace_id and document_uid are required.")
        if not self.persist_directory.exists():
            return 0

        collection = self._get_collection()
        where_filter = self._document_where(
            workspace_id, document_uid.strip(), user_id=user_id
        )
        try:
            existing = collection.get(where=where_filter, include=[])
            ids = list(existing.get("ids") or [])
            if not ids:
                return 0
            collection.delete(ids=ids)
        except Exception as exc:
            LOGGER.warning(
                "ChromaDB delete failed for document %s (%s).",
                document_uid,
                type(exc).__name__,
            )
            raise VectorStoreError(f"Failed to delete document vectors from ChromaDB: {exc}") from exc

        LOGGER.info("Deleted %d vector(s) for document %s from ChromaDB.", len(ids), document_uid)
        return len(ids)

    def count_document_vectors(
        self,
        workspace_id: int,
        document_uid: str,
        *,
        user_id: int | None = None,
    ) -> int:
        """Return the number of vectors currently stored for one document."""
        if workspace_id <= 0 or not document_uid.strip() or not self.persist_directory.exists():
            return 0
        collection = self._get_collection()
        try:
            existing = collection.get(
                where=self._document_where(
                    workspace_id, document_uid.strip(), user_id=user_id
                ),
                include=[],
            )
            return len(existing.get("ids") or [])
        except Exception as exc:
            raise VectorStoreError(f"Failed to count document vectors: {exc}") from exc

    def count_workspace_vectors(
        self, workspace_id: int, *, user_id: int | None = None
    ) -> int:
        """Return total number of stored vectors in the given workspace/user scope."""
        if workspace_id <= 0 or not self.persist_directory.exists():
            return 0
        collection = self._get_collection()
        try:
            existing = collection.get(
                where=self._workspace_where(workspace_id, user_id=user_id),
                include=[],
            )
            return len(existing.get("ids") or [])
        except Exception as exc:
            raise VectorStoreError(f"Failed to count workspace vectors: {exc}") from exc

    def count_total_vectors(self) -> int:
        """Return total vectors persisted in the ChromaDB collection."""
        if not self.persist_directory.exists():
            return 0
        collection = self._get_collection()
        try:
            return int(collection.count())
        except Exception as exc:
            raise VectorStoreError(f"Failed to inspect ChromaDB count: {exc}") from exc

    def query_similar_chunks(
        self,
        query_embedding: Sequence[float],
        *,
        workspace_id: int,
        user_id: int | None = None,
        top_k: int = 5,
        document_uids: Sequence[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Return up to `top_k` nearest chunks in ChromaDB scoped to user/workspace/documents."""
        if workspace_id <= 0:
            raise VectorStoreError("A valid workspace_id is required for retrieval.")
        if not isinstance(top_k, int) or top_k <= 0:
            raise VectorStoreError("top_k must be a positive integer.")
        if isinstance(query_embedding, (str, bytes)) or not isinstance(
            query_embedding, Sequence
        ):
            raise VectorStoreError("query_embedding must be a non-empty float sequence.")

        vec = [float(value) for value in query_embedding]
        if not vec or not all(math.isfinite(value) for value in vec):
            raise VectorStoreError(
                "query_embedding must contain non-empty finite numeric values."
            )

        if not self.persist_directory.exists():
            return []

        scoped_uids: list[str] | None = None
        if document_uids is not None:
            seen_uids: set[str] = set()
            scoped_uids = []
            for raw_uid in document_uids:
                clean_uid = str(raw_uid).strip()
                if clean_uid and clean_uid not in seen_uids:
                    seen_uids.add(clean_uid)
                    scoped_uids.append(clean_uid)
            if not scoped_uids:
                return []

        collection = self._get_collection()
        if scoped_uids is None:
            where_filter: dict[str, Any] = self._workspace_where(workspace_id, user_id=user_id)
            available = self.count_workspace_vectors(workspace_id, user_id=user_id)
        elif len(scoped_uids) == 1:
            where_filter = self._document_where(
                workspace_id, scoped_uids[0], user_id=user_id
            )
            available = self.count_document_vectors(
                workspace_id, scoped_uids[0], user_id=user_id
            )
        else:
            clauses: list[dict[str, Any]] = [
                {"workspace_id": int(workspace_id)},
                {"document_uid": {"$in": scoped_uids}},
            ]
            if user_id is not None:
                clauses.append({"user_id": int(user_id)})
            where_filter = {"$and": clauses}
            try:
                matched = collection.get(where=where_filter, include=[])
                available = len(matched.get("ids") or [])
            except Exception as exc:
                raise VectorStoreError(
                    f"Failed to inspect scoped vector count in ChromaDB: {exc}"
                ) from exc

        if available <= 0:
            return []

        effective_k = min(int(top_k), available)
        try:
            raw = collection.query(
                query_embeddings=[vec],
                n_results=effective_k,
                where=where_filter,
                include=["metadatas", "documents", "distances"],
            )
        except Exception as exc:
            LOGGER.warning(
                "ChromaDB similarity query failed for workspace %s (%s).",
                workspace_id,
                type(exc).__name__,
            )
            raise VectorStoreError(f"Failed to query vectors from ChromaDB: {exc}") from exc

        ids = (raw.get("ids") or [[]])[0] or []
        metadatas = (raw.get("metadatas") or [[]])[0] or []
        documents_text = (raw.get("documents") or [[]])[0] or []
        distances = (raw.get("distances") or [[]])[0] or []

        results: list[RetrievedChunk] = []
        for idx, chunk_id in enumerate(ids):
            meta = metadatas[idx] if idx < len(metadatas) and metadatas[idx] else {}
            raw_meta_uid = meta.get("user_id")
            chunk_user_id = int(raw_meta_uid) if raw_meta_uid is not None else None
            if user_id is not None and chunk_user_id != int(user_id):
                continue
            text = (
                str(documents_text[idx])
                if idx < len(documents_text) and documents_text[idx] is not None
                else ""
            )
            raw_dist = (
                float(distances[idx])
                if idx < len(distances) and distances[idx] is not None
                else 1.0
            )
            similarity = max(-1.0, min(1.0, 1.0 - raw_dist))
            results.append(
                RetrievedChunk(
                    chunk_id=str(meta.get("chunk_id", chunk_id)),
                    document_id=int(meta.get("document_id", 0)),
                    document_uid=str(meta.get("document_uid", "")),
                    workspace_id=int(meta.get("workspace_id", workspace_id)),
                    page_number=int(meta.get("page_number", 0)),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    filename=str(meta.get("filename", "")),
                    source_hash=str(meta.get("source_hash", "")),
                    text=text,
                    char_count=int(meta.get("char_count", len(text))),
                    embedding_model=str(meta.get("embedding_model", "")),
                    embedding_dimension=int(meta.get("embedding_dimension", len(vec))),
                    distance=raw_dist,
                    similarity_score=similarity,
                    user_id=chunk_user_id,
                )
            )
        return results

    def describe(self) -> dict[str, str | bool]:
        """Return safe metadata about the local persistent ChromaDB directory."""
        exists = self.persist_directory.exists()
        return {
            "backend": "ChromaDB",
            "status": "Connected (ChromaDB active)" if exists else "Ready (uninitialized)",
            "path": str(self.persist_directory),
            "collection": self.collection_name,
            "exists": exists,
        }

    def query(self, text: str, top_k: int = 5) -> list[dict[str, str]]:
        """Query the vector store for similar chunks (planned for Cycle 10 RAG)."""
        raise NotImplementedError(
            "Semantic ChromaDB retrieval is planned for Cycle 10 RAG integration."
        )
