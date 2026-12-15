"""Modular pytest unit tests for Cycle 8 chunking and embedding interfaces."""

from __future__ import annotations

import math
import pytest

from database.sqlite_manager import DocumentPageRecord, DocumentRecord
from services.chunking_service import ChunkingError, TextChunker, build_chunk_id
from services.embedding_service import (
    DEFAULT_EMBEDDING_DIMENSION,
    EmbeddingModelError,
    EmbeddingService,
    EmbeddingValidationError,
)

pytestmark = pytest.mark.unit


def test_chunker_validation_and_deterministic_page_chunking() -> None:
    with pytest.raises(ChunkingError):
        TextChunker(chunk_size=0, chunk_overlap=0)
    with pytest.raises(ChunkingError):
        TextChunker(chunk_size=100, chunk_overlap=100)
    with pytest.raises(ChunkingError):
        build_chunk_id("", 1, 1)

    chunker = TextChunker(chunk_size=120, chunk_overlap=20)
    doc = DocumentRecord(
        id=7,
        document_uid="doc_abc123",
        workspace_id=3,
        filename="notes.pdf",
        file_type="pdf",
        file_path="ws_3/notes.pdf",
        file_size_bytes=512,
        status="processed",
        created_at="2026-01-01T00:00:00Z",
        updated_at="2026-01-01T00:00:00Z",
        processed_hash="hash123",
    )
    pages = [
        DocumentPageRecord(
            id=1,
            document_id=7,
            document_uid="doc_abc123",
            workspace_id=3,
            page_number=1,
            text_content=("Sentence one about ChromaDB vector chunking. " * 6).strip(),
            char_count=270,
            created_at="2026-01-01T00:00:00Z",
        )
    ]
    chunks = chunker.chunk_document_pages(doc, pages)
    assert len(chunks) >= 2
    assert chunks[0].chunk_id == "doc_abc123_p1_c1"
    assert chunks[1].chunk_id == "doc_abc123_p1_c2"
    assert all(len(c.text) <= 120 for c in chunks)
    assert all(c.page_number == 1 and c.document_uid == "doc_abc123" for c in chunks)


def test_embedding_service_normalization_validation_and_error_handling(
    fake_embedding_model,
) -> None:
    with pytest.raises(EmbeddingValidationError):
        EmbeddingService(model_name="   ")

    svc = EmbeddingService(model_name="all-MiniLM-L6-v2", model=fake_embedding_model)
    vec = svc.embed_text("ChromaDB vector indexing")
    assert len(vec) == DEFAULT_EMBEDDING_DIMENSION
    assert math.isclose(math.sqrt(sum(v * v for v in vec)), 1.0, rel_tol=1e-5)

    with pytest.raises(EmbeddingValidationError):
        svc.embed_text("   ")
    with pytest.raises(EmbeddingValidationError):
        svc.embed_texts(["ok", ""])

    class _BadDimModel:
        def get_sentence_embedding_dimension(self) -> int:
            return 384

        def encode(self, texts: list[str], **_kwargs: object) -> list[list[float]]:
            return [[1.0, 2.0], [1.0, 2.0, 3.0]]  # inconsistent dimensions in batch

    bad_svc = EmbeddingService(model_name="bad", model=_BadDimModel())
    with pytest.raises(EmbeddingModelError):
        bad_svc.embed_texts(["one", "two"])
