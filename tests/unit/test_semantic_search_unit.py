"""Modular pytest unit tests for Cycle 10 Semantic Search and citation metadata."""

from __future__ import annotations

import pytest

from config.settings import Settings
from database.sqlite_manager import SQLiteManager
from database.vector_store import VectorStoreManager
from services.chunking_service import TextChunker
from services.document_service import DocumentService
from services.embedding_service import EmbeddingService
from services.indexing_service import VectorIndexingService
from services.pdf_service import PDFProcessingService
from services.semantic_search_service import SearchValidationError, SemanticSearchService

pytestmark = pytest.mark.unit


def test_semantic_search_ranking_thresholds_filters_and_excerpts(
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
        sqlite_manager, isolated_settings.data_dir / "documents", vector_store=vector_store
    )
    pdf_svc = PDFProcessingService(sqlite_manager, doc_svc)
    embed_svc = EmbeddingService(model=fake_embedding_model)
    idx_svc = VectorIndexingService(
        sqlite_manager,
        vector_store,
        TextChunker(chunk_size=180, chunk_overlap=20),
        embed_svc,
    )

    doc_chroma = doc_svc.upload_document(
        ws_alice.id,
        "chroma.pdf",
        sample_pdf_factory(["ChromaDB stores normalized embedding vectors cleanly."]),
        user_id=alice.id,
    )
    doc_sqlite = doc_svc.upload_document(
        ws_alice.id,
        "sqlite.pdf",
        sample_pdf_factory(["SQLite database persists notes and user tables."]),
        user_id=alice.id,
    )
    for d in (doc_chroma, doc_sqlite):
        pdf_svc.process_document(ws_alice.id, d.id, user_id=alice.id)
        idx_svc.index_document(ws_alice.id, d.id, user_id=alice.id)

    search_svc = SemanticSearchService(sqlite_manager, vector_store, embed_svc)

    res = search_svc.search(
        ws_alice.id,
        "ChromaDB embedding vectors",
        user_id=alice.id,
        min_similarity=0.5,
    )
    assert res.returned_count == 1
    match = res.matches[0]
    assert match.rank == 1
    assert match.document_id == doc_chroma.id
    assert match.document_name == "chroma.pdf"
    assert match.page_number == 1
    assert match.chunk_id == f"{doc_chroma.document_uid}_p1_c1"
    assert match.relevance_score > 0.5

    # High similarity threshold filters everything out cleanly
    none_res = search_svc.search(
        ws_alice.id,
        "SQLite database",
        user_id=alice.id,
        min_similarity=0.99999,
        document_id=doc_chroma.id,
    )
    assert none_res.matches == []
    assert none_res.returned_count == 0


def test_semantic_search_validation_errors(
    sqlite_manager: SQLiteManager,
    vector_store: VectorStoreManager,
    authenticated_users: dict,
    fake_embedding_model,
) -> None:
    alice = authenticated_users["alice"]
    ws_alice = authenticated_users["ws_alice"]
    search_svc = SemanticSearchService(
        sqlite_manager, vector_store, EmbeddingService(model=fake_embedding_model)
    )

    with pytest.raises(SearchValidationError):
        search_svc.search(ws_alice.id, "   ", user_id=alice.id)
    with pytest.raises(SearchValidationError):
        search_svc.search(ws_alice.id, "q" * 1001, user_id=alice.id)
    with pytest.raises(SearchValidationError):
        search_svc.search(ws_alice.id, "query", top_k=0, user_id=alice.id)
    with pytest.raises(SearchValidationError):
        search_svc.search(ws_alice.id, "query", min_similarity=1.5, user_id=alice.id)
    with pytest.raises(SearchValidationError):
        search_svc.search(ws_alice.id, "query", document_id=99999, user_id=alice.id)
