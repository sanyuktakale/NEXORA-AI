"""Modular pytest unit tests for Cycle 9 RAG retrieval, context construction & citations."""

from __future__ import annotations

import pytest

from config.settings import Settings
from database.sqlite_manager import SQLiteManager
from database.vector_store import VectorStoreManager
from services.ai_service import AIConfigurationError, AIService
from services.chunking_service import TextChunker
from services.document_service import DocumentService
from services.embedding_service import DEFAULT_EMBEDDING_DIMENSION, EmbeddingService
from services.indexing_service import VectorIndexingService
from services.pdf_service import PDFProcessingService
from services.rag_service import (
    INSUFFICIENT_CONTEXT_MESSAGE,
    RAGService,
    RAGSource,
    RAGValidationError,
    _verify_answer_citations,
)

pytestmark = pytest.mark.unit


def _seed_indexed_pdf(
    *,
    sqlite_manager: SQLiteManager,
    vector_store: VectorStoreManager,
    settings: Settings,
    user_id: int,
    workspace_id: int,
    filename: str,
    pages: list[str],
    embed_model,
):
    doc_svc = DocumentService(
        sqlite_manager, settings.data_dir / "documents", vector_store=vector_store
    )
    pdf_svc = PDFProcessingService(sqlite_manager, doc_svc)
    idx_svc = VectorIndexingService(
        sqlite_manager,
        vector_store,
        TextChunker(chunk_size=180, chunk_overlap=25),
        EmbeddingService(model=embed_model),
    )
    from io import BytesIO
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = PdfWriter()
    for txt in pages:
        p = writer.add_blank_page(width=400, height=400)
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        font_ref = writer._add_object(font)
        p[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
        )
        stream = DecodedStreamObject()
        esc = txt.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream.set_data(f"BT /F1 12 Tf 40 320 Td ({esc}) Tj ET".encode("latin-1"))
        p[NameObject("/Contents")] = writer._add_object(stream)
    buf = BytesIO()
    writer.write(buf)
    doc = doc_svc.upload_document(workspace_id, filename, buf.getvalue(), user_id=user_id)
    pdf_svc.process_document(workspace_id, doc.id, user_id=user_id)
    idx_svc.index_document(workspace_id, doc.id, user_id=user_id)
    return doc


def test_rag_empty_collection_and_validation_without_gemini_call(
    isolated_settings: Settings,
    sqlite_manager: SQLiteManager,
    vector_store: VectorStoreManager,
    authenticated_users: dict,
    fake_embedding_model,
    fake_gemini_client_factory,
) -> None:
    alice = authenticated_users["alice"]
    ws_alice = authenticated_users["ws_alice"]
    client = fake_gemini_client_factory(replies=["Should not be called"])
    ai_svc = AIService(isolated_settings, client=client)
    rag = RAGService(
        sqlite_manager,
        vector_store,
        EmbeddingService(model=fake_embedding_model),
        ai_svc,
    )

    with pytest.raises(RAGValidationError):
        rag.ask_question(ws_alice.id, "   ", user_id=alice.id)
    with pytest.raises(RAGValidationError):
        rag.ask_question(ws_alice.id, "Question", top_k=99, user_id=alice.id)

    empty_res = rag.ask_question(ws_alice.id, "What is in my docs?", user_id=alice.id)
    assert empty_res.has_context is False
    assert empty_res.insufficient_context is True
    assert empty_res.sources == []
    assert len(client.models.calls) == 0


def test_rag_context_construction_scoping_and_fabricated_citation_stripping(
    isolated_settings: Settings,
    sqlite_manager: SQLiteManager,
    vector_store: VectorStoreManager,
    authenticated_users: dict,
    fake_embedding_model,
    fake_gemini_client_factory,
) -> None:
    alice = authenticated_users["alice"]
    ws_alice = authenticated_users["ws_alice"]
    doc1 = _seed_indexed_pdf(
        sqlite_manager=sqlite_manager,
        vector_store=vector_store,
        settings=isolated_settings,
        user_id=alice.id,
        workspace_id=ws_alice.id,
        filename="chromadb_guide.pdf",
        pages=["ChromaDB persists 384-dim embeddings locally."],
        embed_model=fake_embedding_model,
    )
    _seed_indexed_pdf(
        sqlite_manager=sqlite_manager,
        vector_store=vector_store,
        settings=isolated_settings,
        user_id=alice.id,
        workspace_id=ws_alice.id,
        filename="sqlite_notes.pdf",
        pages=["SQLite stores relational metadata and user accounts."],
        embed_model=fake_embedding_model,
    )

    # Model hallucinates [Source 99] alongside valid [Source 1]; RAGService strips invalid one
    client = fake_gemini_client_factory(
        replies=["ChromaDB persists 384-dim embeddings locally [Source 1] [Source 99]."]
    )
    rag = RAGService(
        sqlite_manager,
        vector_store,
        EmbeddingService(model=fake_embedding_model),
        AIService(isolated_settings, client=client),
        max_context_chars=500,
    )

    res = rag.ask_question(
        ws_alice.id,
        "How does ChromaDB store embeddings?",
        user_id=alice.id,
        document_id=doc1.id,
    )
    assert res.has_context is True
    assert res.scoped_document_ids == [doc1.id]
    assert len(res.sources) == 1
    assert res.sources[0].filename == "chromadb_guide.pdf"
    assert res.sources[0].cited_in_answer is True
    assert "[Source 99]" not in res.answer
    assert "[unverified source removed]" in res.answer
    assert res.invalid_citations == [99]
    assert res.citation_warning

    # Missing Gemini key raises AIConfigurationError when grounded synthesis runs
    no_key_settings = type(isolated_settings)(**{**isolated_settings.__dict__, "gemini_api_key": ""})
    rag_nokey = RAGService(
        sqlite_manager,
        vector_store,
        EmbeddingService(model=fake_embedding_model),
        AIService(no_key_settings),
    )
    with pytest.raises(AIConfigurationError):
        rag_nokey.ask_question(ws_alice.id, "Explain ChromaDB", user_id=alice.id)


def test_rag_insufficient_evidence_flag(
    isolated_settings: Settings,
    sqlite_manager: SQLiteManager,
    vector_store: VectorStoreManager,
    authenticated_users: dict,
    fake_embedding_model,
    fake_gemini_client_factory,
) -> None:
    alice = authenticated_users["alice"]
    ws_alice = authenticated_users["ws_alice"]
    _seed_indexed_pdf(
        sqlite_manager=sqlite_manager,
        vector_store=vector_store,
        settings=isolated_settings,
        user_id=alice.id,
        workspace_id=ws_alice.id,
        filename="python_notes.pdf",
        pages=["Python uses indentation to define code blocks."],
        embed_model=fake_embedding_model,
    )
    client = fake_gemini_client_factory(replies=[INSUFFICIENT_CONTEXT_MESSAGE])
    rag = RAGService(
        sqlite_manager,
        vector_store,
        EmbeddingService(model=fake_embedding_model),
        AIService(isolated_settings, client=client),
    )
    res = rag.ask_question(ws_alice.id, "What is the moon radius?", user_id=alice.id)
    assert res.insufficient_context is True


def _sample_rag_sources() -> list[RAGSource]:
    return [
        RAGSource(
            source_number=1,
            chunk_id="doc_1_p1_c1",
            document_id=1,
            document_uid="doc_1",
            filename="report.pdf",
            page_number=1,
            chunk_index=1,
            similarity_score=0.91,
            snippet="Report page 1",
            text="Report page 1 content.",
            char_count=22,
            embedding_model="all-MiniLM-L6-v2",
            citation_label="[Source 1] report.pdf — Page 1, Chunk #1",
        ),
        RAGSource(
            source_number=2,
            chunk_id="doc_2_p3_c1",
            document_id=2,
            document_uid="doc_2",
            filename="notes.pdf",
            page_number=3,
            chunk_index=1,
            similarity_score=0.84,
            snippet="Notes page 3",
            text="Notes page 3 content.",
            char_count=21,
            embedding_model="all-MiniLM-L6-v2",
            citation_label="[Source 2] notes.pdf — Page 3, Chunk #1",
        ),
    ]


def test_citation_parser_supports_plain_and_pipe_metadata_and_rejects_malformed() -> None:
    """Verify [Source N] and [Source N | File: ...] parsing, deduplication, and sanitization."""
    sources = _sample_rag_sources()

    # 1. Plain [Source 1]
    cleaned, updated, valid, invalid, warn = _verify_answer_citations(
        "Summary point [Source 1].", sources
    )
    assert valid == [1]
    assert invalid == []
    assert warn == ""
    assert updated[0].cited_in_answer is True
    assert updated[1].cited_in_answer is False
    assert cleaned == "Summary point [Source 1]."

    # 2 & 3. Pipe-delimited metadata & case-insensitive multi-source + repeated deduplication
    cleaned, updated, valid, invalid, warn = _verify_answer_citations(
        "First [Source 1 | File: report.pdf | Page: 1], repeat [Source 1], "
        "second [source 2 | File: notes.pdf | Page: 3].",
        sources,
    )
    assert valid == [1, 2]
    assert invalid == []
    assert warn == ""
    assert [s.cited_in_answer for s in updated] == [True, True]

    # 4. Invalid / out-of-range source numbers (both plain and pipe-delimited) are sanitized
    cleaned, updated, valid, invalid, warn = _verify_answer_citations(
        "Grounded [Source 1 | File: report.pdf | Page: 1] plus [Source 0] and "
        "[Source 3 | File: missing.pdf | Page: 2] and [Source 99].",
        sources,
    )
    assert valid == [1]
    assert invalid == [0, 3, 99]
    assert "[Source 1 | File: report.pdf | Page: 1]" in cleaned
    assert "[Source 0]" not in cleaned
    assert "[Source 3 | File: missing.pdf | Page: 2]" not in cleaned
    assert "[Source 99]" not in cleaned
    assert cleaned.count("[unverified source removed]") == 3
    assert "Removed unverified citation reference(s)" in warn

    # 5. Malformed citation syntax must not match as valid or fabricated citations
    malformed = (
        "[Source] [Source abc] [Source -1] [Source 1a] [Source 1.5] "
        "[Source 1 extra] [Source 1 | ] Source 1 [Source 1\n| File: notes.pdf]"
    )
    cleaned, updated, valid, invalid, warn = _verify_answer_citations(malformed, sources)
    assert valid == []
    assert invalid == []
    assert warn == ""
    assert all(not s.cited_in_answer for s in updated)
    assert cleaned == malformed


def test_rag_pipeline_preserves_retrieved_metadata_over_llm_citation_text(
    isolated_settings: Settings,
    sqlite_manager: SQLiteManager,
    vector_store: VectorStoreManager,
    authenticated_users: dict,
    fake_embedding_model,
    fake_gemini_client_factory,
) -> None:
    """Confirm displayed RAGSource metadata always comes from retrieved records, never LLM text."""
    alice = authenticated_users["alice"]
    ws_alice = authenticated_users["ws_alice"]
    _seed_indexed_pdf(
        sqlite_manager=sqlite_manager,
        vector_store=vector_store,
        settings=isolated_settings,
        user_id=alice.id,
        workspace_id=ws_alice.id,
        filename="true_architecture.pdf",
        pages=[
            "ChromaDB persists vectors locally.",
            "SQLite stores workspace metadata reliably.",
        ],
        embed_model=fake_embedding_model,
    )
    # Gemini echoes full pipe citation with inaccurate/spoofed filename & page plus invalid [Source 5]
    client = fake_gemini_client_factory(
        replies=[
            "ChromaDB stores vectors locally [source 1 | File: spoofed.pdf | Page: 999]. "
            "SQLite stores metadata [Source 2 | File: true_architecture.pdf | Page: 2] "
            "[Source 5 | File: phantom.pdf | Page: 8]."
        ]
    )
    rag = RAGService(
        sqlite_manager,
        vector_store,
        EmbeddingService(model=fake_embedding_model),
        AIService(isolated_settings, client=client),
    )

    res = rag.ask_question(ws_alice.id, "How does ChromaDB store vectors?", user_id=alice.id)
    assert res.cited_source_numbers == [1, 2]
    assert res.invalid_citations == [5]
    assert "[Source 5" not in res.answer
    assert "[unverified source removed]" in res.answer

    # Authoritative retrieved source metadata is never overwritten by LLM text
    by_num = {src.source_number: src for src in res.sources}
    assert by_num[1].filename == "true_architecture.pdf"
    assert by_num[1].cited_in_answer is True
    assert by_num[2].filename == "true_architecture.pdf"
    assert by_num[2].cited_in_answer is True
    assert all("spoofed.pdf" not in src.citation_label for src in res.sources)
    assert all(src.page_number in {1, 2} for src in res.sources)
