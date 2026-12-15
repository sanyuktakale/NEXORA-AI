"""Document vector-indexing orchestration service for NEXORA AI (Cycle 8)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib

from database.sqlite_manager import (
    DatabaseError,
    DocumentPageRecord,
    DocumentRecord,
    SQLiteManager,
)
from database.vector_store import (
    StoredVectorRecord,
    VectorStoreError,
    VectorStoreManager,
)
from services.chunking_service import ChunkingError, TextChunk, TextChunker
from services.embedding_service import EmbeddingError, EmbeddingService
from utils.helpers import get_logger

LOGGER = get_logger("nexora.services.indexing")


class IndexingError(Exception):
    """Raised when a document is ineligible for vector indexing."""


@dataclass(frozen=True)
class IndexingResult:
    """Structured outcome returned by `VectorIndexingService.index_document`."""

    document: DocumentRecord
    chunks: list[TextChunk]
    status: str
    skipped: bool
    chunk_count: int
    embedding_dimension: int
    embedding_model: str
    message: str


def compute_extracted_content_hash(
    pages: Sequence[DocumentPageRecord],
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> str:
    """Compute a deterministic digest of extracted page text and chunking config."""
    digest = hashlib.sha256()
    digest.update(f"chunk_size={chunk_size};chunk_overlap={chunk_overlap};".encode("utf-8"))
    for page in sorted(pages, key=lambda item: item.page_number):
        digest.update(f"p={page.page_number}:len={len(page.text_content)}:".encode("utf-8"))
        digest.update(page.text_content.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


class VectorIndexingService:
    """Coordinates page chunking, Sentence Transformer embeddings, and ChromaDB persistence."""

    def __init__(
        self,
        sqlite_manager: SQLiteManager,
        vector_store: VectorStoreManager,
        chunker: TextChunker,
        embedding_service: EmbeddingService,
    ) -> None:
        self._sqlite_manager = sqlite_manager
        self._vector_store = vector_store
        self._chunker = chunker
        self._embedding_service = embedding_service

    @property
    def embedding_service(self) -> EmbeddingService:
        """Return the configured embedding service."""
        return self._embedding_service

    @property
    def vector_store(self) -> VectorStoreManager:
        """Return the configured ChromaDB manager."""
        return self._vector_store

    def get_total_indexed_chunks(
        self, workspace_id: int, *, user_id: int | None = None
    ) -> int:
        """Return total indexed vector chunks recorded in SQLite for `workspace_id`."""
        return self._sqlite_manager.get_total_indexed_chunks(
            workspace_id, user_id=user_id
        )

    def list_document_vectors(
        self,
        workspace_id: int,
        document_id: int,
        *,
        user_id: int | None = None,
        include_embeddings: bool = False,
    ) -> list[StoredVectorRecord]:
        """List stored vector records from ChromaDB for a workspace document."""
        document = self._sqlite_manager.get_document_by_id(
            workspace_id, document_id, user_id=user_id
        )
        if document is None:
            raise IndexingError(
                "The selected document was not found in the active workspace."
            )
        return self._vector_store.list_document_vectors(
            workspace_id,
            document.document_uid,
            user_id=user_id,
            include_embeddings=include_embeddings,
        )

    def delete_document_vectors(
        self, workspace_id: int, document_id: int, *, user_id: int | None = None
    ) -> int:
        """Delete a document's vectors from ChromaDB and reset SQLite indexing status."""
        document = self._sqlite_manager.get_document_by_id(
            workspace_id, document_id, user_id=user_id
        )
        if document is None:
            return 0
        deleted_count = self._vector_store.delete_document_vectors(
            workspace_id,
            document.document_uid,
            user_id=user_id,
        )
        self._sqlite_manager.save_document_indexing_status(
            workspace_id,
            document_id,
            vector_status="not_indexed",
            vector_chunk_count=0,
            indexed_hash="",
            embedding_model="",
            indexing_error="",
            indexed_at="",
            user_id=user_id,
        )
        return deleted_count

    def _record_indexing_failure(
        self,
        workspace_id: int,
        document: DocumentRecord,
        error_message: str,
        *,
        user_id: int | None = None,
    ) -> IndexingResult:
        existing_count = 0
        try:
            existing_count = self._vector_store.count_document_vectors(
                workspace_id,
                document.document_uid,
                user_id=user_id,
            )
        except VectorStoreError:
            existing_count = document.vector_chunk_count

        updated = self._sqlite_manager.save_document_indexing_status(
            workspace_id,
            document.id,
            vector_status="failed",
            vector_chunk_count=existing_count,
            indexed_hash=document.indexed_hash,
            embedding_model=self._embedding_service.model_name,
            indexing_error=error_message,
            user_id=user_id,
        )
        final_doc = updated if updated is not None else document
        return IndexingResult(
            document=final_doc,
            chunks=[],
            status="failed",
            skipped=False,
            chunk_count=existing_count,
            embedding_dimension=0,
            embedding_model=self._embedding_service.model_name,
            message=error_message,
        )

    def index_document(
        self,
        workspace_id: int,
        document_id: int,
        *,
        user_id: int | None = None,
        force: bool = False,
    ) -> IndexingResult:
        """Chunk extracted SQLite pages, generate embeddings, and store them in ChromaDB."""
        document = self._sqlite_manager.get_document_by_id(
            workspace_id, document_id, user_id=user_id
        )
        if document is None:
            raise IndexingError(
                "The selected document was not found in the active workspace."
            )
        if document.status != "processed":
            raise IndexingError(
                "Only PDF documents with extracted text (`processed`) can be indexed. "
                "Run PDF processing first."
            )

        pages = self._sqlite_manager.list_document_pages(
            workspace_id, document_id, user_id=user_id
        )
        if not pages:
            raise IndexingError(
                "No extracted page text was found for this document in SQLite."
            )

        content_hash = compute_extracted_content_hash(
            pages,
            chunk_size=self._chunker.chunk_size,
            chunk_overlap=self._chunker.chunk_overlap,
        )
        model_name = self._embedding_service.model_name

        if (
            not force
            and document.vector_status == "indexed"
            and document.indexed_hash == content_hash
            and document.embedding_model == model_name
        ):
            try:
                stored_vectors = self._vector_store.list_document_vectors(
                    workspace_id,
                    document.document_uid,
                    user_id=user_id,
                    include_embeddings=False,
                )
            except VectorStoreError as exc:
                return self._record_indexing_failure(
                    workspace_id, document, str(exc), user_id=user_id
                )

            if stored_vectors:
                dimension = stored_vectors[0].embedding_dimension
                return IndexingResult(
                    document=document,
                    chunks=[],
                    status="indexed",
                    skipped=True,
                    chunk_count=len(stored_vectors),
                    embedding_dimension=dimension,
                    embedding_model=model_name,
                    message=(
                        "Extracted content and embedding model are unchanged; "
                        "skipped redundant re-indexing."
                    ),
                )

        try:
            chunks = self._chunker.chunk_document_pages(
                document,
                pages,
                source_hash=content_hash,
            )
            embeddings = self._embedding_service.embed_texts(
                [chunk.text for chunk in chunks]
            )
            stored_count = self._vector_store.replace_document_chunks(
                document,
                chunks,
                embeddings,
                embedding_model=model_name,
            )
        except (ChunkingError, EmbeddingError, VectorStoreError) as exc:
            LOGGER.warning(
                "Vector indexing failed for document %s (%s).",
                document.document_uid,
                type(exc).__name__,
            )
            return self._record_indexing_failure(
                workspace_id, document, str(exc), user_id=user_id
            )
        except DatabaseError:
            raise

        dimension = len(embeddings[0])
        updated_doc = self._sqlite_manager.save_document_indexing_status(
            workspace_id,
            document.id,
            vector_status="indexed",
            vector_chunk_count=stored_count,
            indexed_hash=content_hash,
            embedding_model=model_name,
            indexing_error="",
            user_id=user_id,
        )
        final_doc = updated_doc if updated_doc is not None else document

        LOGGER.info(
            "Indexed %d vector chunk(s) for document %s using '%s'.",
            stored_count,
            document.document_uid,
            model_name,
        )
        return IndexingResult(
            document=final_doc,
            chunks=chunks,
            status="indexed",
            skipped=False,
            chunk_count=stored_count,
            embedding_dimension=dimension,
            embedding_model=model_name,
            message=(
                f"Indexed {stored_count} chunk(s) into ChromaDB "
                f"({dimension}D via '{model_name}')."
            ),
        )
