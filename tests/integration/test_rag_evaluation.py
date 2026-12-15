"""Cycle 16 Part B/C/D – Automated RAG evaluation & adversarial checks.

Executes the real local NEXORA RAG stack (pypdf extraction -> TextChunker ->
all-MiniLM-L6-v2 embeddings -> ChromaDB vector store -> RAGService) over the
annotated multi-document evaluation dataset (`evaluation/rag_eval_dataset.py`)
with a context-only mocked Gemini generator (zero live Gemini calls).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from config.settings import Settings
from evaluation.rag_eval_dataset import DEFAULT_EVAL_CASES, DEFAULT_EVAL_DOCUMENTS
from evaluation.rag_evaluator import (
    _evaluate_case,
    render_markdown_report,
    run_rag_evaluation,
)
from services.ai_service import AIService
from services.chunking_service import TextChunker
from services.document_service import DocumentService
from services.embedding_service import DEFAULT_EMBEDDING_MODEL, EmbeddingService
from services.indexing_service import VectorIndexingService
from services.pdf_service import PDFProcessingService
from services.rag_service import RAGService
from services.workspace_service import WorkspaceService

pytestmark = pytest.mark.workflow


def test_rag_eval_dataset_covers_all_required_categories_and_sources() -> None:
    """Confirm dataset annotates single-passage, multi-passage, multi-doc, insufficient & unrelated cases."""
    categories = {case.category for case in DEFAULT_EVAL_CASES}
    assert categories == {
        "single_passage",
        "multi_passage",
        "multi_document",
        "insufficient_evidence",
        "unrelated",
    }
    doc_pages = {doc.filename: len(doc.pages) for doc in DEFAULT_EVAL_DOCUMENTS}
    for case in DEFAULT_EVAL_CASES:
        assert case.expected_answer_summary.strip()
        if case.expect_insufficient:
            assert case.expected_sources == ()
        else:
            assert case.expected_sources
            for exp in case.expected_sources:
                assert exp.filename in doc_pages
                assert 1 <= exp.page_number <= doc_pages[exp.filename]


def test_rag_evaluation_offline_with_real_minilm_and_chromadb() -> None:
    """Evaluate real pypdf + all-MiniLM-L6-v2 + ChromaDB retrieval across all 10 cases."""
    report = run_rag_evaluation(mode="mocked")

    assert report.mode == "mocked"
    assert report.total_cases == 10
    assert report.retrieval_hit_rate == 100.0
    assert report.citation_validity_rate == 100.0
    assert report.insufficient_handling_rate == 100.0
    assert report.passed_cases == 10
    assert report.failed_cases == 0
    assert report.ingestion_ms > 0
    assert report.average_latency_ms > 0

    markdown = render_markdown_report(report)
    assert "| Test Case | Category |" in markdown
    for case in DEFAULT_EVAL_CASES:
        assert case.case_id in markdown


def test_rag_evaluation_detects_unsupported_answer_and_fabricated_citation(
    isolated_settings: Settings,
    fake_embedding_model,
    sample_pdf_factory,
) -> None:
    """Verify evaluator catches hallucinated facts from irrelevant chunks and invalid citations."""
    ws_svc = WorkspaceService(isolated_settings)
    ws_svc.initialize_storage()
    db = ws_svc.sqlite_manager
    vs = ws_svc.vector_store
    ws = ws_svc.initialize_workspace()

    doc_svc = DocumentService(db, isolated_settings.data_dir / "documents", vector_store=vs)
    pdf_svc = PDFProcessingService(db, doc_svc)
    embed_svc = EmbeddingService(model_name=DEFAULT_EMBEDDING_MODEL, model=fake_embedding_model)
    idx_svc = VectorIndexingService(
        db,
        vs,
        TextChunker(chunk_size=240, chunk_overlap=40),
        embed_svc,
    )

    doc = doc_svc.upload_document(
        ws.id,
        "q3_budget_memo.pdf",
        sample_pdf_factory(["Project Aurora Q3 cloud GPU reserve is INR 480,000."]),
    )
    pdf_svc.process_document(ws.id, doc.id)
    idx_svc.index_document(ws.id, doc.id)

    hallucinating_client = SimpleNamespace(
        models=SimpleNamespace(
            generate_content=lambda **_kw: SimpleNamespace(
                text="Q4 marketing budget is INR 480,000 per [Source 99]."
            ),
            list=lambda: [],
        )
    )
    rag_svc = RAGService(db, vs, embed_svc, AIService(isolated_settings, client=hallucinating_client))
    unrelated_case = next(
        c for c in DEFAULT_EVAL_CASES if c.case_id == "eval_08_insufficient_q4_marketing"
    )
    res = rag_svc.ask_question(ws.id, unrelated_case.question)

    assert 99 in res.invalid_citations
    assert res.citation_warning

    case_outcome = _evaluate_case(unrelated_case, res, latency_ms=1.0)
    assert case_outcome.citation_valid is False
    assert case_outcome.grounded_pass is False
    assert case_outcome.passed is False
