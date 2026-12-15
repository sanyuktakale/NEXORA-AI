"""Standalone semantic search service over ChromaDB document vectors (Cycle 10)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from time import perf_counter
from typing import Final

from database.sqlite_manager import DocumentRecord, SQLiteManager
from database.vector_store import VectorStoreError, VectorStoreManager
from services.embedding_service import EmbeddingError, EmbeddingService
from services.retrieval_helpers import (
    RetrievalScope,
    make_focused_excerpt,
    resolve_document_scope,
)
from utils.helpers import get_logger

LOGGER = get_logger("nexora.services.semantic_search")

DEFAULT_SEARCH_TOP_K: Final[int] = 5
MAX_SEARCH_TOP_K: Final[int] = 20
MAX_SEARCH_QUERY_CHARS: Final[int] = 1000
DEFAULT_EXCERPT_CHARS: Final[int] = 280
DEFAULT_MIN_SIMILARITY: Final[float] = 0.20

RELEVANCE_SCORE_EXPLANATION: Final[str] = (
    "Relevance scores show cosine similarity in [-1.0, 1.0] computed as "
    "(1 - cosine distance) over normalized embeddings. Higher scores indicate "
    "closer semantic similarity to your query, not a probability or truth guarantee."
)


class SemanticSearchError(Exception):
    """Base exception raised by the Cycle 10 semantic search layer."""


class SearchValidationError(SemanticSearchError):
    """Raised when a search query, filter, threshold, or top-k parameter is invalid."""


class SearchStorageError(SemanticSearchError):
    """Raised when query embedding or ChromaDB similarity retrieval fails."""


@dataclass(frozen=True)
class SearchMatch:
    """Single ranked document chunk returned by semantic similarity search."""

    rank: int
    chunk_id: str
    document_id: int
    document_uid: str
    workspace_id: int
    document_name: str
    page_number: int
    chunk_index: int
    excerpt: str
    full_chunk_text: str
    char_count: int
    cosine_distance: float
    relevance_score: float
    embedding_model: str
    vector_status: str = "indexed"
    file_path: str = ""


@dataclass(frozen=True)
class SearchResult:
    """Structured result returned by `SemanticSearchService.search`."""

    query: str
    matches: list[SearchMatch]
    scope_type: str
    scope_label: str
    scoped_document_ids: list[int]
    scoped_document_uids: list[str]
    top_k: int
    min_similarity: float | None
    raw_candidate_count: int
    returned_count: int
    embedding_model: str
    duration_ms: float
    relevance_guide: str
    status_message: str


class SemanticSearchService:
    """Pure-Python semantic search service independent of RAG generation and UI."""

    def __init__(
        self,
        sqlite_manager: SQLiteManager,
        vector_store: VectorStoreManager,
        embedding_service: EmbeddingService,
        *,
        default_top_k: int = DEFAULT_SEARCH_TOP_K,
        default_min_similarity: float | None = DEFAULT_MIN_SIMILARITY,
        excerpt_chars: int = DEFAULT_EXCERPT_CHARS,
    ) -> None:
        if isinstance(default_top_k, bool) or not isinstance(default_top_k, int) or not (
            1 <= default_top_k <= MAX_SEARCH_TOP_K
        ):
            raise ValueError(
                f"default_top_k must be an integer between 1 and {MAX_SEARCH_TOP_K}."
            )
        if default_min_similarity is not None:
            if (
                isinstance(default_min_similarity, bool)
                or not isinstance(default_min_similarity, (int, float))
                or not math.isfinite(float(default_min_similarity))
                or not (-1.0 <= float(default_min_similarity) <= 1.0)
            ):
                raise ValueError("default_min_similarity must be between -1.0 and 1.0.")
        if isinstance(excerpt_chars, bool) or not isinstance(excerpt_chars, int) or excerpt_chars < 60:
            raise ValueError("excerpt_chars must be an integer of at least 60.")

        self._sqlite_manager = sqlite_manager
        self._vector_store = vector_store
        self._embedding_service = embedding_service
        self._default_top_k = default_top_k
        self._default_min_similarity = (
            float(default_min_similarity) if default_min_similarity is not None else None
        )
        self._excerpt_chars = excerpt_chars

    @property
    def default_top_k(self) -> int:
        """Return default maximum number of ranked matches."""
        return self._default_top_k

    @property
    def default_min_similarity(self) -> float | None:
        """Return default cosine similarity threshold if configured."""
        return self._default_min_similarity

    @property
    def embedding_model(self) -> str:
        """Return the shared embedding model identifier."""
        return self._embedding_service.model_name

    def list_searchable_documents(
        self, workspace_id: int, *, user_id: int | None = None
    ) -> list[DocumentRecord]:
        """Return documents in `workspace_id` that currently have ChromaDB vectors."""
        if not isinstance(workspace_id, int) or workspace_id <= 0:
            return []
        docs = self._sqlite_manager.list_documents(workspace_id, user_id=user_id)
        return [
            doc
            for doc in docs
            if doc.vector_status in {"indexed", "stale"} and doc.vector_chunk_count > 0
        ]

    def get_workspace_vector_count(
        self, workspace_id: int, *, user_id: int | None = None
    ) -> int:
        """Return total ChromaDB vectors stored in `workspace_id`."""
        if not isinstance(workspace_id, int) or workspace_id <= 0:
            return 0
        return self._vector_store.count_workspace_vectors(workspace_id, user_id=user_id)

    def _empty_result(
        self,
        *,
        query: str,
        scope: RetrievalScope,
        top_k: int,
        min_similarity: float | None,
        raw_candidate_count: int,
        duration_ms: float,
        status_message: str,
    ) -> SearchResult:
        return SearchResult(
            query=query,
            matches=[],
            scope_type=scope.scope_type,
            scope_label=scope.scope_label,
            scoped_document_ids=scope.scoped_document_ids,
            scoped_document_uids=scope.scoped_document_uids,
            top_k=top_k,
            min_similarity=min_similarity,
            raw_candidate_count=raw_candidate_count,
            returned_count=0,
            embedding_model=self._embedding_service.model_name,
            duration_ms=duration_ms,
            relevance_guide=RELEVANCE_SCORE_EXPLANATION,
            status_message=status_message,
        )

    def search(
        self,
        workspace_id: int,
        query: str,
        *,
        user_id: int | None = None,
        document_id: int | None = None,
        document_ids: Sequence[int] | None = None,
        top_k: int | None = None,
        min_similarity: float | None = None,
        use_default_threshold: bool = True,
    ) -> SearchResult:
        """Embed a natural-language query and return ranked matching chunks from ChromaDB."""
        started = perf_counter()

        if not isinstance(query, str) or not query.strip():
            raise SearchValidationError("Please enter a natural-language search query.")
        clean_query = query.strip()
        if len(clean_query) > MAX_SEARCH_QUERY_CHARS:
            raise SearchValidationError(
                f"Search query is too long ({len(clean_query)} characters). "
                f"Please keep queries under {MAX_SEARCH_QUERY_CHARS} characters."
            )

        effective_top_k = self._default_top_k if top_k is None else top_k
        if isinstance(effective_top_k, bool) or not isinstance(effective_top_k, int) or not (
            1 <= effective_top_k <= MAX_SEARCH_TOP_K
        ):
            raise SearchValidationError(
                f"top_k must be an integer between 1 and {MAX_SEARCH_TOP_K}."
            )

        effective_threshold: float | None
        if min_similarity is not None:
            if (
                isinstance(min_similarity, bool)
                or not isinstance(min_similarity, (int, float))
                or not math.isfinite(float(min_similarity))
                or not (-1.0 <= float(min_similarity) <= 1.0)
            ):
                raise SearchValidationError("min_similarity must be between -1.0 and 1.0.")
            effective_threshold = float(min_similarity)
        elif use_default_threshold:
            effective_threshold = self._default_min_similarity
        else:
            effective_threshold = None

        scope = resolve_document_scope(
            self._sqlite_manager,
            self._vector_store,
            workspace_id,
            user_id=user_id,
            document_id=document_id,
            document_ids=document_ids,
            validation_error_cls=SearchValidationError,
            storage_error_cls=SearchStorageError,
        )
        if scope.empty_reason is not None:
            elapsed_ms = round((perf_counter() - started) * 1000.0, 2)
            return self._empty_result(
                query=clean_query,
                scope=scope,
                top_k=effective_top_k,
                min_similarity=effective_threshold,
                raw_candidate_count=0,
                duration_ms=elapsed_ms,
                status_message=scope.empty_reason,
            )

        try:
            query_embedding = self._embedding_service.embed_text(clean_query)
        except EmbeddingError as exc:
            LOGGER.warning("Semantic search query embedding failed (%s)", type(exc).__name__)
            raise SearchStorageError(f"Failed to embed search query: {exc}") from exc

        try:
            retrieved = self._vector_store.query_similar_chunks(
                query_embedding,
                workspace_id=workspace_id,
                user_id=user_id,
                top_k=effective_top_k,
                document_uids=(
                    scope.scoped_document_uids if scope.scope_type == "document" else None
                ),
            )
        except VectorStoreError as exc:
            LOGGER.warning("Semantic search ChromaDB retrieval failed (%s)", type(exc).__name__)
            raise SearchStorageError(f"Failed to search ChromaDB vectors: {exc}") from exc

        if not retrieved:
            elapsed_ms = round((perf_counter() - started) * 1000.0, 2)
            return self._empty_result(
                query=clean_query,
                scope=scope,
                top_k=effective_top_k,
                min_similarity=effective_threshold,
                raw_candidate_count=0,
                duration_ms=elapsed_ms,
                status_message="No matching document chunks were found in ChromaDB.",
            )

        # Rank strictly by similarity_score descending, breaking exact ties deterministically.
        ranked_raw = sorted(
            retrieved,
            key=lambda item: (-item.similarity_score, item.page_number, item.chunk_index, item.chunk_id),
        )

        matches: list[SearchMatch] = []
        for candidate in ranked_raw:
            if (
                effective_threshold is not None
                and candidate.similarity_score < effective_threshold
            ):
                continue
            doc_record = scope.documents_by_uid.get(candidate.document_uid)
            if user_id is not None and doc_record is None:
                continue
            doc_name = doc_record.filename if doc_record is not None else candidate.filename
            doc_id = doc_record.id if doc_record is not None else candidate.document_id
            vector_status = doc_record.vector_status if doc_record is not None else "indexed"
            file_path = doc_record.file_path if doc_record is not None else ""
            excerpt = make_focused_excerpt(
                candidate.text,
                query=clean_query,
                limit=self._excerpt_chars,
            )
            if not excerpt:
                continue

            matches.append(
                SearchMatch(
                    rank=len(matches) + 1,
                    chunk_id=candidate.chunk_id,
                    document_id=doc_id,
                    document_uid=candidate.document_uid,
                    workspace_id=candidate.workspace_id,
                    document_name=doc_name,
                    page_number=candidate.page_number,
                    chunk_index=candidate.chunk_index,
                    excerpt=excerpt,
                    full_chunk_text=candidate.text,
                    char_count=candidate.char_count,
                    cosine_distance=candidate.distance,
                    relevance_score=candidate.similarity_score,
                    embedding_model=candidate.embedding_model,
                    vector_status=vector_status,
                    file_path=file_path,
                )
            )

        elapsed_ms = round((perf_counter() - started) * 1000.0, 2)
        if not matches:
            threshold_label = (
                f"{effective_threshold:.2f}" if effective_threshold is not None else "0.00"
            )
            return self._empty_result(
                query=clean_query,
                scope=scope,
                top_k=effective_top_k,
                min_similarity=effective_threshold,
                raw_candidate_count=len(ranked_raw),
                duration_ms=elapsed_ms,
                status_message=(
                    f"No passages met the minimum similarity threshold ({threshold_label}). "
                    "Try broader terms or lower the similarity threshold."
                ),
            )

        LOGGER.info(
            "Completed semantic search (scope=%s, candidates=%d, returned=%d, ms=%.2f).",
            scope.scope_type,
            len(ranked_raw),
            len(matches),
            elapsed_ms,
        )
        return SearchResult(
            query=clean_query,
            matches=matches,
            scope_type=scope.scope_type,
            scope_label=scope.scope_label,
            scoped_document_ids=scope.scoped_document_ids,
            scoped_document_uids=(
                scope.scoped_document_uids
                if scope.scope_type == "document"
                else list(dict.fromkeys(m.document_uid for m in matches))
            ),
            top_k=effective_top_k,
            min_similarity=effective_threshold,
            raw_candidate_count=len(ranked_raw),
            returned_count=len(matches),
            embedding_model=self._embedding_service.model_name,
            duration_ms=elapsed_ms,
            relevance_guide=RELEVANCE_SCORE_EXPLANATION,
            status_message=(
                f"Found {len(matches)} matching passage(s) across "
                f"{len({m.document_uid for m in matches})} document(s)."
            ),
        )
