"""Modular pytest unit tests for ChromaDB vector store and indexing service."""

from __future__ import annotations

import pytest

from config.settings import Settings
from database.sqlite_manager import SQLiteManager
from database.vector_store import VectorStoreError, VectorStoreManager
from services.chunking_service import TextChunker
from services.document_service import DocumentService
from services.embedding_service import EmbeddingService
from services.indexing_service import IndexingError, VectorIndexingService
from services.pdf_service import PDFProcessingService

pytestmark = pytest.mark.unit


def test_chromadb_indexing_persistence_dedup_and_deletion(
    isolated_settings: Settings,
    sqlite_manager: SQLiteManager,
    vector_store: VectorStoreManager,
    authenticated_users: dict,
    fake_embedding_model,
    sample_pdf_factory,
) -> None:
    alice = authenticated_users["alice"]
    ws_alice = authenticated_users["ws_alice"]
    doc_svc = DocumentService(
        sqlite_manager,
        isolated_settings.data_dir / "documents",
        vector_store=vector_store,
    )
    pdf_svc = PDFProcessingService(sqlite_manager, doc_svc)
    embed_svc = EmbeddingService(model=fake_embedding_model)
    idx_svc = VectorIndexingService(
        sqlite_manager,
        vector_store,
        TextChunker(chunk_size=160, chunk_overlap=25),
        embed_svc,
    )

    doc = doc_svc.upload_document(
        ws_alice.id,
        "vectors.pdf",
        sample_pdf_factory(["ChromaDB stores dense embedding vectors persistently."]),
        user_id=alice.id,
    )
    pdf_svc.process_document(ws_alice.id, doc.id, user_id=alice.id)

    first = idx_svc.index_document(ws_alice.id, doc.id, user_id=alice.id)
    assert first.skipped is False
    assert first.chunk_count >= 1
    assert first.embedding_dimension == 384

    # Re-indexing unchanged content skips cleanly without duplicates
    second = idx_svc.index_document(ws_alice.id, doc.id, user_id=alice.id)
    assert second.skipped is True
    assert vector_store.count_workspace_vectors(ws_alice.id, user_id=alice.id) == first.chunk_count

    # Persistence across fresh VectorStoreManager instance on same directory
    reopened = VectorStoreManager(isolated_settings.chroma_db_path)
    q_vec = embed_svc.embed_text("ChromaDB embedding vectors")
    hits = reopened.query_similar_chunks(
        q_vec, workspace_id=ws_alice.id, user_id=alice.id, top_k=3
    )
    assert len(hits) == first.chunk_count
    assert hits[0].user_id == alice.id

    # Deleting document removes both disk file and ChromaDB vectors
    assert doc_svc.delete_document(ws_alice.id, doc.id, user_id=alice.id) is True
    assert reopened.count_workspace_vectors(ws_alice.id, user_id=alice.id) == 0


def test_chromadb_and_indexing_invalid_inputs(
    sqlite_manager: SQLiteManager,
    vector_store: VectorStoreManager,
    authenticated_users: dict,
    fake_embedding_model,
) -> None:
    alice = authenticated_users["alice"]
    ws_alice = authenticated_users["ws_alice"]
    idx_svc = VectorIndexingService(
        sqlite_manager,
        vector_store,
        TextChunker(chunk_size=150, chunk_overlap=20),
        EmbeddingService(model=fake_embedding_model),
    )

    with pytest.raises(IndexingError):
        idx_svc.index_document(ws_alice.id, 99999, user_id=alice.id)
    with pytest.raises(VectorStoreError):
        vector_store.query_similar_chunks([0.1, 0.2], workspace_id=0)
    with pytest.raises(VectorStoreError):
        vector_store.query_similar_chunks([], workspace_id=ws_alice.id)
