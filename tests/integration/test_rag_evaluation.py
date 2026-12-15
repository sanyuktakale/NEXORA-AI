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
from evaluation.rag_eval_dataset import (
    DEFAULT_EVAL_CASES,
    DEFAULT_EVAL_DOCUMENTS,
    DEFAULT_EVAL_TOP_K,
    ExpectedSource,
    RAGEvalCase,
)
from evaluation.rag_evaluator import (
    _GroundedContextModelsAPI,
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
from services.rag_service import (
    DEFAULT_RAG_TOP_K,
    INSUFFICIENT_CONTEXT_MESSAGE,
    RAGResult,
    RAGService,
    RAGSource,
)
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
        assert case.top_k == DEFAULT_EVAL_TOP_K == DEFAULT_RAG_TOP_K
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
    assert report.citation_recall_rate == 100.0
    assert 0.0 < report.citation_precision_rate <= 100.0
    assert report.insufficient_handling_rate == 100.0
    assert report.passed_cases == 10
    assert report.failed_cases == 0
    assert report.ingestion_ms > 0
    assert report.average_latency_ms > 0

    markdown = render_markdown_report(report)
    assert "| Test Case | Category |" in markdown
    assert "Citation P / R" in markdown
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


def _make_eval_prompt(context_body: str, question: str) -> list[SimpleNamespace]:
    prompt_text = (
        "Search Scope: All workspace documents\n\n"
        f"<retrieved_context>\n{context_body}\n</retrieved_context>\n\n"
        f"Question: {question}\n\n"
        "Instructions:\n- Answer only from <retrieved_context>."
    )
    return [SimpleNamespace(parts=[SimpleNamespace(text=prompt_text)])]


def test_grounded_simulator_handles_unseen_queries_common_words_and_empty_context() -> None:
    """Verify generic evidence check accepts grounded unseen queries and rejects weak/empty ones."""
    sim = _GroundedContextModelsAPI()
    sample_ctx = (
        "[Source 1 | File: solar_handbook.pdf | Doc ID: doc_111 | Page: 2 | Chunk: 1]\n"
        "Photovoltaic inverters convert direct current into grid-synchronized alternating current at 98% efficiency.\n"
        "Preventive thermal inspection checks inverter cooling fans every 90 days."
    )

    # 1. Relevant unseen query with strong supporting sentence is accepted with source tag
    supported = sim.generate_content(
        model="mock",
        contents=_make_eval_prompt(
            sample_ctx,
            "How often should inverter cooling fans undergo thermal inspection?",
        ),
        config=None,
    )
    assert "[Source 1]" in supported.text
    assert "90 days" in supported.text
    assert supported.text != INSUFFICIENT_CONTEXT_MESSAGE

    # 2. Unseen completely unrelated query is rejected cleanly
    unseen_unrelated = sim.generate_content(
        model="mock",
        contents=_make_eval_prompt(
            sample_ctx,
            "What is the orbital period of Jupiter's moon Europa?",
        ),
        config=None,
    )
    assert unseen_unrelated.text == INSUFFICIENT_CONTEXT_MESSAGE

    # 3. Common words or single-word overlap alone do not establish evidence
    common_word_only = sim.generate_content(
        model="mock",
        contents=_make_eval_prompt(
            sample_ctx,
            "What is the annual dental insurance reimbursement efficiency limit for contractors?",
        ),
        config=None,
    )
    assert common_word_only.text == INSUFFICIENT_CONTEXT_MESSAGE

    # 4. Empty context, stopword-only, and short unanswerable queries return insufficient context
    for bad_ctx, bad_q in (
        ("", "How efficient are photovoltaic inverters?"),
        ("   ", "How efficient are photovoltaic inverters?"),
        (sample_ctx, "Why is that so?"),
        (sample_ctx, "   "),
    ):
        outcome = sim.generate_content(
            model="mock",
            contents=_make_eval_prompt(bad_ctx, bad_q),
            config=None,
        )
        assert outcome.text == INSUFFICIENT_CONTEXT_MESSAGE

    # 5. Simulator accepts short single-keyword queries only when directly present
    short_supported = sim.generate_content(
        model="mock",
        contents=_make_eval_prompt(sample_ctx, "Photovoltaic?"),
        config=None,
    )
    assert "[Source 1]" in short_supported.text


def test_grounded_simulator_is_case_id_and_dataset_independent() -> None:
    """Confirm offline simulator gives identical output regardless of dataset case IDs/filenames."""
    sim = _GroundedContextModelsAPI()
    ctx_a = (
        "[Source 1 | File: custom_notes_alpha.pdf | Doc ID: doc_a | Page: 1 | Chunk: 1]\n"
        "Lithium batteries operate safely between 15 and 35 degrees Celsius during rapid charging."
    )
    ctx_b = (
        "[Source 1 | File: completely_renamed_file.pdf | Doc ID: doc_b | Page: 4 | Chunk: 2]\n"
        "Lithium batteries operate safely between 15 and 35 degrees Celsius during rapid charging."
    )
    q = "Between what temperatures do lithium batteries operate safely during charging?"
    reply_a = sim.generate_content(model="mock", contents=_make_eval_prompt(ctx_a, q), config=None)
    reply_b = sim.generate_content(model="mock", contents=_make_eval_prompt(ctx_b, q), config=None)
    assert reply_a.text == reply_b.text
    assert "15 and 35 degrees Celsius" in reply_a.text

    # Negative: verify simulator has no hardcoded case IDs or negative dataset topic lists
    import inspect
    import evaluation.rag_evaluator as eval_mod

    sim_source = inspect.getsource(eval_mod._GroundedContextModelsAPI)
    for forbidden in ("eval_08", "eval_09", "eval_10", "sourdough", "focaccia", "specific_missing"):
        assert forbidden not in sim_source


def _make_source(
    num: int,
    filename: str,
    page: int,
    *,
    chunk_idx: int = 1,
    verified: bool = True,
) -> RAGSource:
    return RAGSource(
        source_number=num,
        chunk_id=f"uid_{filename}_p{page}_c{chunk_idx}",
        document_id=num,
        document_uid=f"uid_{filename}",
        filename=filename,
        page_number=page,
        chunk_index=chunk_idx,
        similarity_score=0.85 - (num * 0.05),
        snippet="Fact snippet.",
        text="Alpha fact and Beta fact.",
        char_count=25,
        embedding_model=DEFAULT_EMBEDDING_MODEL,
        citation_label=f"[Source {num}] {filename} — Page {page}, Chunk #{chunk_idx}",
        cited_in_answer=False,
        verified_chunk=verified,
    )


def _make_rag_result(
    sources: list[RAGSource],
    *,
    cited_nums: list[int],
    invalid_nums: list[int] | None = None,
    citation_warning: str = "",
) -> RAGResult:
    invalid = list(invalid_nums or [])
    return RAGResult(
        question="Synthetic citation check?",
        answer="Alpha fact and Beta fact.",
        sources=sources,
        scope_type="workspace",
        scope_label="All workspace documents",
        scoped_document_ids=[1, 2],
        scoped_document_uids=["uid_a", "uid_b"],
        top_k=DEFAULT_RAG_TOP_K,
        retrieved_count=len(sources),
        context_char_count=50,
        model="mock",
        has_context=True,
        insufficient_context=False,
        cited_source_numbers=cited_nums,
        invalid_citations=invalid,
        citation_warning=citation_warning,
    )


def test_citation_metrics_for_single_and_multi_source_cases() -> None:
    """Verify strict multi-source citation precision, recall, duplicates, and invalid refs."""
    multi_case = RAGEvalCase(
        case_id="cit_multi",
        category="multi_document",
        question="Combine Alpha and Beta facts?",
        scope_filename=None,
        expected_sources=(ExpectedSource("doc_a.pdf", 1), ExpectedSource("doc_b.pdf", 2)),
        expected_answer_summary="Alpha and Beta",
        expected_facts=("Alpha fact", "Beta fact"),
    )
    single_case = RAGEvalCase(
        case_id="cit_single",
        category="single_passage",
        question="What is Alpha?",
        scope_filename=None,
        expected_sources=(ExpectedSource("doc_a.pdf", 1),),
        expected_answer_summary="Alpha",
        expected_facts=("Alpha fact",),
    )
    s1 = _make_source(1, "doc_a.pdf", 1, chunk_idx=1)
    s2 = _make_source(2, "doc_b.pdf", 2, chunk_idx=1)
    s3 = _make_source(3, "extra_c.pdf", 1, chunk_idx=1)
    s4_same_page = _make_source(4, "doc_a.pdf", 1, chunk_idx=2)

    # 1. Both expected sources cited -> complete coverage (precision=1.0, recall=1.0)
    both_ok = _evaluate_case(multi_case, _make_rag_result([s1, s2], cited_nums=[1, 2]), 1.0)
    assert both_ok.citation_precision == 1.0
    assert both_ok.citation_recall == 1.0
    assert both_ok.citation_valid is True
    assert both_ok.passed is True

    # 2. Only one expected source cited -> incomplete coverage (recall=0.5 -> fails)
    partial = _evaluate_case(multi_case, _make_rag_result([s1, s2], cited_nums=[1]), 1.0)
    assert partial.citation_precision == 1.0
    assert partial.citation_recall == 0.5
    assert partial.citation_valid is False
    assert partial.passed is False
    assert "Incomplete citation coverage" in partial.notes

    # 3. No citations -> fails with zero precision and recall
    empty_cites = _evaluate_case(multi_case, _make_rag_result([s1, s2], cited_nums=[]), 1.0)
    assert empty_cites.citation_precision == 0.0
    assert empty_cites.citation_recall == 0.0
    assert empty_cites.citation_valid is False
    assert empty_cites.passed is False

    # 4. Invalid / fabricated source references -> fails and penalizes precision
    invalid_ref = _evaluate_case(
        multi_case,
        _make_rag_result(
            [s1, s2],
            cited_nums=[1, 2],
            invalid_nums=[99],
            citation_warning="Removed [Source 99]",
        ),
        1.0,
    )
    assert invalid_ref.citation_recall == 1.0
    assert invalid_ref.citation_precision == pytest.approx(2 / 3, abs=1e-4)
    assert invalid_ref.citation_valid is False
    assert invalid_ref.passed is False

    # Unverified retrieved chunk metadata is rejected too
    unverified_s2 = _make_source(2, "doc_b.pdf", 2, verified=False)
    unverified_ref = _evaluate_case(
        multi_case,
        _make_rag_result([s1, unverified_s2], cited_nums=[1, 2]),
        1.0,
    )
    assert unverified_ref.citation_valid is False
    assert unverified_ref.citation_recall == 0.5

    # 5. Duplicate citations ([1, 1] and distinct chunk IDs on same page) do not inflate recall
    dup_nums = _evaluate_case(multi_case, _make_rag_result([s1, s2], cited_nums=[1, 1]), 1.0)
    assert dup_nums.citation_recall == 0.5
    assert dup_nums.citation_precision == 1.0
    assert dup_nums.citation_valid is False

    dup_same_page = _evaluate_case(
        multi_case, _make_rag_result([s1, s2, s4_same_page], cited_nums=[1, 4]), 1.0
    )
    assert dup_same_page.citation_recall == 0.5
    assert dup_same_page.citation_valid is False

    # 6. Single-source citations: matching source passes, wrong retrieved source fails
    single_ok = _evaluate_case(single_case, _make_rag_result([s1, s3], cited_nums=[1]), 1.0)
    assert single_ok.citation_precision == 1.0
    assert single_ok.citation_recall == 1.0
    assert single_ok.citation_valid is True

    single_wrong = _evaluate_case(single_case, _make_rag_result([s1, s3], cited_nums=[3]), 1.0)
    assert single_wrong.citation_precision == 0.0
    assert single_wrong.citation_recall == 0.0
    assert single_wrong.citation_valid is False

    # 7 & 8. Multi-source citation precision & recall with extra unrelated retrieved citation
    extra_cited = _evaluate_case(
        multi_case, _make_rag_result([s1, s2, s3], cited_nums=[1, 2, 3]), 1.0
    )
    assert extra_cited.citation_precision == pytest.approx(2 / 3, abs=1e-4)
    assert extra_cited.citation_recall == 1.0
    assert extra_cited.citation_valid is True

    partial_with_extra = _evaluate_case(
        multi_case, _make_rag_result([s1, s2, s3], cited_nums=[1, 3]), 1.0
    )
    assert partial_with_extra.citation_precision == 0.5
    assert partial_with_extra.citation_recall == 0.5
    assert partial_with_extra.citation_valid is False
