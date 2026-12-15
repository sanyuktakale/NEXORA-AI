"""Repeatable RAG evaluation harness for NEXORA AI (Cycle 16).

Runs the real NEXORA ingestion and retrieval stack inside an isolated temporary
workspace:
    DocumentService -> PDFProcessingService -> TextChunker -> EmbeddingService
    -> VectorIndexingService -> ChromaDB VectorStoreManager -> RAGService

Supports two explicitly separated evaluation modes:
- ``mocked``: Uses a context-grounded local Gemini simulator that inspects only
  ``<retrieved_context>`` and ``Question:`` in the prompt (zero network calls,
  zero external API cost).
- ``live``: Uses the configured ``AIService`` / Google Gemini API via environment
  configuration (opt-in only; never leaks secrets).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
import re
import sys
import tempfile
from time import perf_counter
from types import SimpleNamespace
from typing import Sequence

from config.settings import PROJECT_ROOT, Settings
from database.sqlite_manager import DocumentRecord
from evaluation.rag_eval_dataset import (
    DEFAULT_EVAL_CASES,
    DEFAULT_EVAL_DOCUMENTS,
    EvalDocumentSpec,
    RAGEvalCase,
    build_eval_pdf_bytes,
)
from services.ai_service import AIService, AIServiceError
from services.auth_service import AuthService
from services.chunking_service import TextChunker
from services.document_service import DocumentService
from services.embedding_service import DEFAULT_EMBEDDING_MODEL, EmbeddingService
from services.indexing_service import VectorIndexingService
from services.pdf_service import PDFProcessingService
from services.rag_service import (
    INSUFFICIENT_CONTEXT_MESSAGE,
    RAGError,
    RAGResult,
    RAGService,
)
from services.workspace_service import WorkspaceService

# General-purpose English function words (articles, pronouns, auxiliaries,
# prepositions, conjunctions, and question words) with zero dataset-specific
# or domain-specific entries.
_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "above",
        "after",
        "again",
        "against",
        "all",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "down",
        "during",
        "each",
        "few",
        "for",
        "from",
        "further",
        "had",
        "has",
        "have",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "herself",
        "him",
        "himself",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "itself",
        "just",
        "may",
        "me",
        "might",
        "more",
        "most",
        "must",
        "my",
        "myself",
        "no",
        "nor",
        "not",
        "now",
        "of",
        "off",
        "on",
        "once",
        "only",
        "or",
        "other",
        "our",
        "ours",
        "ourselves",
        "out",
        "over",
        "own",
        "same",
        "she",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "whose",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
    }
)

_SOURCE_BLOCK_RE = re.compile(
    r"\[Source\s+(?P<num>\d+)\s+\|\s+File:\s+(?P<file>[^|\n]+)\s+\|\s+"
    r"Doc ID:\s+[^|\n]+\s+\|\s+Page:\s+(?P<page>\d+)\s+\|\s+Chunk:\s+\d+\]\n"
    r"(?P<body>.*?)(?=\n\n---\n\n\[Source\s+|\Z)",
    flags=re.DOTALL,
)


def _stem_token(tok: str) -> str:
    """Apply lightweight generic English suffix normalization."""
    word = tok
    if len(word) > 4 and word.endswith("es"):
        word = word[:-2]
    elif len(word) > 4 and word.endswith("s"):
        word = word[:-1]
    for suffix in ("ing", "ed"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            word = word[: -len(suffix)]
            if len(word) >= 4 and word[-1] == word[-2] and word[-1] not in {"s", "l"}:
                word = word[:-1]
            break
    return word


def _tokenize(text: str) -> set[str]:
    """Normalize text into meaningful alphanumeric stems without dataset heuristics."""
    return {
        _stem_token(tok)
        for tok in re.findall(r"[a-z0-9]+", text.lower())
        if len(tok) >= 2 and tok not in _STOPWORDS
    }


def _split_clauses(question: str) -> list[str]:
    """Split compound questions on conjunction boundaries for per-clause checks."""
    return [
        part.strip()
        for part in re.split(r"\band\b", question, flags=re.IGNORECASE)
        if part.strip()
    ]


class _GroundedContextModelsAPI:
    """Deterministic offline LLM simulator for repeatable RAG retrieval checks.

    Reads only ``<retrieved_context>`` and ``Question:`` from the rendered RAG
    prompt (never case IDs, dataset labels, expected filenames, or expected
    answers) and checks general meaningful-term coverage and sentence-level
    co-occurrence.

    Limitation: lexical token/clause overlap verifies that retrieved chunks
    cover query terms, and is **not** equivalent to Gemini semantic reasoning.
    """

    def __init__(self, model_name: str = "mocked-grounded-rag-eval") -> None:
        self._model_name = model_name
        self.call_count = 0

    def generate_content(self, *, model: str, contents: object, config: object) -> object:
        self.call_count += 1
        prompt = contents[0].parts[0].text  # type: ignore[index]

        ctx_match = re.search(
            r"<retrieved_context>\n(.*?)\n</retrieved_context>",
            prompt,
            flags=re.DOTALL,
        )
        q_match = re.search(r"Question:\s*(.+?)\n\nInstructions:", prompt, flags=re.DOTALL)
        context_body = ctx_match.group(1) if ctx_match else ""
        question = q_match.group(1).strip() if q_match else ""

        blocks: list[tuple[int, str]] = []
        for match in _SOURCE_BLOCK_RE.finditer(context_body):
            blocks.append((int(match.group("num")), match.group("body").strip()))

        if not blocks or not question:
            return SimpleNamespace(text=INSUFFICIENT_CONTEXT_MESSAGE)

        q_tokens = _tokenize(question)
        if not q_tokens:
            return SimpleNamespace(text=INSUFFICIENT_CONTEXT_MESSAGE)

        context_text_only = "\n".join(body for _, body in blocks)
        all_context_tokens = _tokenize(context_text_only)
        if not all_context_tokens:
            return SimpleNamespace(text=INSUFFICIENT_CONTEXT_MESSAGE)

        q_overlap = q_tokens & all_context_tokens
        min_required_hits = 1 if len(q_tokens) == 1 else 2
        if len(q_overlap) < min_required_hits:
            return SimpleNamespace(text=INSUFFICIENT_CONTEXT_MESSAGE)

        overall_coverage = len(q_overlap) / len(q_tokens)
        if overall_coverage < 0.60:
            return SimpleNamespace(text=INSUFFICIENT_CONTEXT_MESSAGE)

        # Ensure every substantive clause in compound questions has adequate support.
        clauses = _split_clauses(question)
        if len(clauses) > 1:
            for clause in clauses:
                clause_tokens = _tokenize(clause)
                if len(clause_tokens) >= 2:
                    clause_hits = len(clause_tokens & all_context_tokens)
                    if clause_hits < 2 or (clause_hits / len(clause_tokens)) < 0.50:
                        return SimpleNamespace(text=INSUFFICIENT_CONTEXT_MESSAGE)

        # Require supporting evidence at the sentence level (2+ meaningful terms for
        # multi-term questions) so isolated single common words do not pass.
        min_sentence_hits = 1 if len(q_tokens) == 1 else 2
        selected_snippets: list[str] = []
        used_sentences: set[str] = set()
        strong_sentence_found = False

        for src_num, block_text in blocks:
            sentences = [
                s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", block_text) if s.strip()
            ]
            for sentence in sentences:
                sent_tokens = _tokenize(sentence)
                overlap = len(q_tokens & sent_tokens)
                if overlap >= min_sentence_hits and sentence not in used_sentences:
                    strong_sentence_found = True
                    used_sentences.add(sentence)
                    selected_snippets.append(f"{sentence} [Source {src_num}]")

        if not strong_sentence_found or not selected_snippets:
            return SimpleNamespace(text=INSUFFICIENT_CONTEXT_MESSAGE)

        return SimpleNamespace(text=" ".join(selected_snippets))

    def list(self) -> list[object]:
        return []


@dataclass(frozen=True)
class RAGEvalCaseResult:
    """Measured outcome for a single RAG evaluation test case."""

    case_id: str
    category: str
    question: str
    scope_label: str
    expected_sources: tuple[tuple[str, int], ...]
    expected_answer_summary: str
    retrieved_sources: list[dict[str, object]]
    retrieval_hit: bool
    generated_answer: str
    cited_sources: list[str]
    citation_precision: float
    citation_recall: float
    citation_valid: bool
    insufficient_context: bool
    grounded_pass: bool
    latency_ms: float
    passed: bool
    error: str = ""
    notes: str = ""


@dataclass(frozen=True)
class RAGEvaluationReport:
    """Aggregate RAG evaluation report over all dataset cases."""

    mode: str
    model_name: str
    embedding_model: str
    ingestion_ms: float
    total_cases: int
    passed_cases: int
    failed_cases: int
    retrieval_hit_rate: float
    citation_validity_rate: float
    citation_precision_rate: float
    citation_recall_rate: float
    insufficient_handling_rate: float
    average_latency_ms: float
    case_results: list[RAGEvalCaseResult] = field(default_factory=list)


def _evaluate_case(case: RAGEvalCase, result: RAGResult, latency_ms: float) -> RAGEvalCaseResult:
    """Score retrieval coverage, groundedness, citation precision, and citation recall.

    Citation rules:
    - Duplicate source citations are deduplicated so repeated references to the same
      ``(filename, page_number)`` never inflate coverage or precision.
    - All cited source numbers are verified against retrieved ``RAGResult.sources``
      metadata (`verified_chunk`, `chunk_id`, `document_uid`, `page_number > 0`).
    - For single- and multi-source answerable cases, ``citation_valid`` requires zero
      invalid/unverified citations AND complete coverage (``citation_recall == 1.0``)
      of all annotated ``expected_sources``.
    """
    retrieved_dicts = [
        {
            "source_number": src.source_number,
            "filename": src.filename,
            "page_number": src.page_number,
            "chunk_id": src.chunk_id,
            "similarity_score": round(src.similarity_score, 4),
        }
        for src in result.sources
    ]
    retrieved_pairs = {(src.filename, src.page_number) for src in result.sources}
    expected_pairs = tuple((exp.filename, exp.page_number) for exp in case.expected_sources)
    expected_set = set(expected_pairs)

    if case.expect_insufficient:
        retrieval_hit = True
    else:
        retrieval_hit = all(pair in retrieved_pairs for pair in expected_pairs)

    source_by_num = {src.source_number: src for src in result.sources}
    unique_cited_nums = list(dict.fromkeys(result.cited_source_numbers))
    unique_invalid_nums = list(dict.fromkeys(result.invalid_citations))

    cited_sources: list[str] = []
    cited_pairs: set[tuple[str, int]] = set()
    unmatched_valid_nums: list[int] = []
    unverified_cited_nums: list[int] = []

    for num in unique_cited_nums:
        src = source_by_num.get(num)
        if src is None:
            unmatched_valid_nums.append(num)
            continue
        is_verified = bool(
            src.verified_chunk
            and src.chunk_id
            and src.document_uid
            and src.page_number > 0
        )
        cited_sources.append(f"[Source {num}] {src.filename} (Page {src.page_number})")
        if not is_verified:
            unverified_cited_nums.append(num)
            continue
        cited_pairs.add((src.filename, src.page_number))

    bad_ref_count = (
        len(unique_invalid_nums)
        + len(unmatched_valid_nums)
        + len(unverified_cited_nums)
    )
    has_invalid_refs = bool(bad_ref_count > 0 or result.citation_warning)

    citation_notes: list[str] = []
    if has_invalid_refs:
        citation_notes.append(
            f"Invalid citation reference(s) (invalid={unique_invalid_nums}, "
            f"unmatched={unmatched_valid_nums}, unverified={unverified_cited_nums})"
        )

    if expected_set:
        matched_expected = cited_pairs & expected_set
        missing_expected = sorted(expected_set - cited_pairs)
        citation_recall = len(matched_expected) / len(expected_set)
        total_cited_units = len(cited_pairs) + bad_ref_count
        citation_precision = (
            len(matched_expected) / total_cited_units if total_cited_units > 0 else 0.0
        )
        citation_valid = (
            (not has_invalid_refs)
            and bool(cited_pairs)
            and (citation_recall == 1.0)
        )
        if not cited_pairs and not has_invalid_refs:
            citation_notes.append("No supporting citations included in answer")
        elif missing_expected:
            citation_notes.append(
                f"Incomplete citation coverage (recall={citation_recall:.2f}: "
                f"missing {missing_expected})"
            )
    elif case.expect_insufficient:
        if not has_invalid_refs and not cited_pairs:
            citation_precision = 1.0
            citation_recall = 1.0
            citation_valid = True
        else:
            citation_precision = 0.0
            citation_recall = 0.0
            citation_valid = False
            if cited_pairs:
                citation_notes.append(
                    f"Unexpected citations on insufficient-evidence response ({sorted(cited_pairs)})"
                )
    else:
        citation_precision = 1.0 if (cited_pairs and not has_invalid_refs) else 0.0
        citation_recall = citation_precision
        citation_valid = bool(cited_pairs) and not has_invalid_refs

    answer_lower = result.answer.lower()
    context_lower = " ".join(src.text.lower() for src in result.sources)
    if case.expect_insufficient:
        has_forbidden = any(fact.lower() in answer_lower for fact in case.forbidden_facts)
        grounded_pass = result.insufficient_context and not has_forbidden
    else:
        facts_in_answer = all(fact.lower() in answer_lower for fact in case.expected_facts)
        facts_in_context = all(fact.lower() in context_lower for fact in case.expected_facts)
        grounded_pass = (
            (not result.insufficient_context) and facts_in_answer and facts_in_context
        )

    notes_parts: list[str] = []
    if not retrieval_hit:
        notes_parts.append(
            f"Missing expected source(s) {list(expected_pairs)} in retrieved {sorted(retrieved_pairs)}"
        )
    if not citation_valid:
        detail = "; ".join(citation_notes) if citation_notes else f"cited={cited_sources}"
        notes_parts.append(f"Citation check failed: {detail}")
    if not grounded_pass:
        notes_parts.append(
            f"Grounding check failed (insufficient={result.insufficient_context})"
        )

    passed = retrieval_hit and citation_valid and grounded_pass
    return RAGEvalCaseResult(
        case_id=case.case_id,
        category=case.category,
        question=case.question,
        scope_label=result.scope_label,
        expected_sources=expected_pairs,
        expected_answer_summary=case.expected_answer_summary,
        retrieved_sources=retrieved_dicts,
        retrieval_hit=retrieval_hit,
        generated_answer=result.answer,
        cited_sources=cited_sources,
        citation_precision=round(citation_precision, 4),
        citation_recall=round(citation_recall, 4),
        citation_valid=citation_valid,
        insufficient_context=result.insufficient_context,
        grounded_pass=grounded_pass,
        latency_ms=round(latency_ms, 2),
        passed=passed,
        notes="; ".join(notes_parts) if notes_parts else "Passed all checks.",
    )


def run_rag_evaluation(
    *,
    mode: str = "mocked",
    documents: Sequence[EvalDocumentSpec] = DEFAULT_EVAL_DOCUMENTS,
    cases: Sequence[RAGEvalCase] = DEFAULT_EVAL_CASES,
    embedding_model: object | None = None,
    chunk_size: int = 700,
    chunk_overlap: int = 120,
) -> RAGEvaluationReport:
    """Ingest `documents` in isolated storage and evaluate `cases` through `RAGService`."""
    if mode not in {"mocked", "live"}:
        raise ValueError("mode must be 'mocked' or 'live'.")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        if mode == "live":
            base_settings = Settings.from_env()
            if not base_settings.has_gemini_key:
                raise RuntimeError(
                    "Live RAG evaluation requires GEMINI_API_KEY configured in environment/.env."
                )
            settings = Settings(
                app_name=base_settings.app_name,
                app_env="eval",
                app_port=base_settings.app_port,
                data_dir=tmp / "data",
                assets_dir=tmp / "assets",
                sqlite_db_path=tmp / "data" / "eval_nexora.db",
                chroma_db_path=tmp / "eval_chroma_db",
                embedding_model=DEFAULT_EMBEDDING_MODEL,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                gemini_api_key=base_settings.gemini_api_key,
                gemini_model=base_settings.gemini_model,
                auth_secret_key="eval-secret-key-not-used-in-prod",
            )
            ai_service = AIService(settings)
            model_label = settings.gemini_model
        else:
            settings = Settings(
                app_name="NEXORA AI",
                app_env="eval",
                app_port=8501,
                data_dir=tmp / "data",
                assets_dir=tmp / "assets",
                sqlite_db_path=tmp / "data" / "eval_nexora.db",
                chroma_db_path=tmp / "eval_chroma_db",
                embedding_model=DEFAULT_EMBEDDING_MODEL,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                gemini_api_key="mocked-eval-gemini-key",
                gemini_model="mocked-grounded-rag-eval",
                auth_secret_key="mocked-eval-auth-secret",
            )
            ai_service = AIService(
                settings,
                client=SimpleNamespace(models=_GroundedContextModelsAPI()),
            )
            model_label = "mocked-grounded-rag-eval"

        ingest_start = perf_counter()
        ws_svc = WorkspaceService(settings)
        ws_svc.initialize_storage()
        db = ws_svc.sqlite_manager
        vs = ws_svc.vector_store
        auth = AuthService(db, session_secret=settings.auth_secret_key)
        eval_user = auth.register_user(
            "rag_evaluator", "eval@example.com", "EvalPass123!", display_name="RAG Evaluator"
        )
        ws = ws_svc.ensure_user_workspace(eval_user.id, display_name=eval_user.display_name)

        doc_svc = DocumentService(db, settings.data_dir / "documents", vector_store=vs)
        pdf_svc = PDFProcessingService(db, doc_svc)
        embed_svc = EmbeddingService(
            model_name=DEFAULT_EMBEDDING_MODEL,
            model=embedding_model,
        )
        idx_svc = VectorIndexingService(
            db,
            vs,
            TextChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap),
            embed_svc,
        )
        rag_svc = RAGService(db, vs, embed_svc, ai_service)

        docs_by_name: dict[str, DocumentRecord] = {}
        for spec in documents:
            uploaded = doc_svc.upload_document(
                ws.id,
                spec.filename,
                build_eval_pdf_bytes(spec.pages),
                user_id=eval_user.id,
            )
            pdf_res = pdf_svc.process_document(ws.id, uploaded.id, user_id=eval_user.id)
            if pdf_res.status != "processed":
                raise RuntimeError(f"Failed to extract PDF '{spec.filename}': {pdf_res.message}")
            idx_res = idx_svc.index_document(ws.id, uploaded.id, user_id=eval_user.id)
            if idx_res.status != "indexed":
                raise RuntimeError(f"Failed to index PDF '{spec.filename}': {idx_res.message}")
            docs_by_name[spec.filename] = idx_res.document

        ingestion_ms = (perf_counter() - ingest_start) * 1000.0

        case_results: list[RAGEvalCaseResult] = []
        for case in cases:
            doc_id = docs_by_name[case.scope_filename].id if case.scope_filename else None
            t0 = perf_counter()
            try:
                rag_res = rag_svc.ask_question(
                    ws.id,
                    case.question,
                    user_id=eval_user.id,
                    document_id=doc_id,
                    top_k=case.top_k,
                )
                elapsed_ms = (perf_counter() - t0) * 1000.0
                case_results.append(_evaluate_case(case, rag_res, elapsed_ms))
            except (RAGError, AIServiceError, Exception) as exc:
                elapsed_ms = (perf_counter() - t0) * 1000.0
                expected_pairs = tuple(
                    (exp.filename, exp.page_number) for exp in case.expected_sources
                )
                case_results.append(
                    RAGEvalCaseResult(
                        case_id=case.case_id,
                        category=case.category,
                        question=case.question,
                        scope_label=case.scope_filename or "All workspace documents",
                        expected_sources=expected_pairs,
                        expected_answer_summary=case.expected_answer_summary,
                        retrieved_sources=[],
                        retrieval_hit=False,
                        generated_answer="",
                        cited_sources=[],
                        citation_precision=0.0,
                        citation_recall=0.0,
                        citation_valid=False,
                        insufficient_context=False,
                        grounded_pass=False,
                        latency_ms=round(elapsed_ms, 2),
                        passed=False,
                        error=f"{type(exc).__name__}: {exc}",
                        notes=f"Request failed with {type(exc).__name__}: {exc}",
                    )
                )

    total = len(case_results)
    passed_count = sum(1 for r in case_results if r.passed)
    answerable = [r for r in case_results if r.expected_sources]
    insufficient_cases = [
        r for r, c in zip(case_results, cases) if c.expect_insufficient
    ]
    retrieval_rate = (
        sum(1 for r in answerable if r.retrieval_hit) / len(answerable)
        if answerable
        else 1.0
    )
    citation_rate = (
        sum(1 for r in case_results if r.citation_valid) / total if total else 0.0
    )
    avg_precision = (
        sum(r.citation_precision for r in answerable) / len(answerable)
        if answerable
        else 1.0
    )
    avg_recall = (
        sum(r.citation_recall for r in answerable) / len(answerable)
        if answerable
        else 1.0
    )
    insuff_rate = (
        sum(1 for r in insufficient_cases if r.grounded_pass) / len(insufficient_cases)
        if insufficient_cases
        else 1.0
    )
    avg_latency = sum(r.latency_ms for r in case_results) / total if total else 0.0

    return RAGEvaluationReport(
        mode=mode,
        model_name=model_label,
        embedding_model=DEFAULT_EMBEDDING_MODEL,
        ingestion_ms=round(ingestion_ms, 2),
        total_cases=total,
        passed_cases=passed_count,
        failed_cases=total - passed_count,
        retrieval_hit_rate=round(retrieval_rate * 100.0, 1),
        citation_validity_rate=round(citation_rate * 100.0, 1),
        citation_precision_rate=round(avg_precision * 100.0, 1),
        citation_recall_rate=round(avg_recall * 100.0, 1),
        insufficient_handling_rate=round(insuff_rate * 100.0, 1),
        average_latency_ms=round(avg_latency, 2),
        case_results=case_results,
    )


def _escape_md(text: str, limit: int = 160) -> str:
    clean = " ".join(text.replace("|", "\\|").splitlines()).strip()
    if len(clean) > limit:
        clean = clean[: limit - 3].rstrip() + "..."
    return clean


def render_markdown_report(report: RAGEvaluationReport) -> str:
    """Format a `RAGEvaluationReport` as a readable Markdown table and summary."""
    lines = [
        f"### RAG Evaluation Summary (`mode={report.mode}`, `llm={report.model_name}`)",
        "",
        f"- **Embedding model:** `{report.embedding_model}`",
        f"- **Corpus ingestion time (PDF extraction + chunking + embedding + ChromaDB):** `{report.ingestion_ms} ms`",
        f"- **Cases evaluated:** `{report.total_cases}` (`{report.passed_cases}` passed, `{report.failed_cases}` failed)",
        f"- **Answerable-source retrieval recall:** `{report.retrieval_hit_rate}%`",
        f"- **Citation validity rate (strict full coverage):** `{report.citation_validity_rate}%`",
        f"- **Answerable citation precision / recall:** `{report.citation_precision_rate}%` / `{report.citation_recall_rate}%`",
        f"- **Insufficient/unrelated refusal accuracy:** `{report.insufficient_handling_rate}%`",
        f"- **Average query latency:** `{report.average_latency_ms} ms`",
        "",
        "| Test Case | Category | Expected Answer / Source | Retrieved Source(s) | Citation P / R | Generated Answer | Latency (ms) | Result | Notes / Errors |",
        "|---|---|---|---|---|---|---:|---|---|",
    ]
    for item in report.case_results:
        exp_src = (
            ", ".join(f"`{fn}` p.{pg}" for fn, pg in item.expected_sources)
            if item.expected_sources
            else "None (insufficient evidence)"
        )
        expected_col = f"{_escape_md(item.expected_answer_summary, 90)} ({exp_src})"
        if item.retrieved_sources:
            ret_col = ", ".join(
                f"[S{s['source_number']}] `{s['filename']}` p.{s['page_number']} ({s['similarity_score']})"
                for s in item.retrieved_sources
            )
        else:
            ret_col = "None"
        cit_pr_col = f"{item.citation_precision:.2f} / {item.citation_recall:.2f}"
        ans_col = _escape_md(item.generated_answer or item.error or "(empty)", 130)
        status_col = "PASS" if item.passed else "FAIL"
        notes_col = _escape_md(item.error or item.notes, 110)
        lines.append(
            f"| `{item.case_id}` | `{item.category}` | {expected_col} | {ret_col} | {cit_pr_col} | {ans_col} | {item.latency_ms} | **{status_col}** | {notes_col} |"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run NEXORA Cycle 16 RAG Evaluation.")
    parser.add_argument(
        "--mode",
        choices=("mocked", "live"),
        default="mocked",
        help="Evaluation mode ('mocked' for offline CI/tests, 'live' for real Gemini API).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional Markdown file path to write the rendered evaluation report.",
    )
    args = parser.parse_args(argv)
    report = run_rag_evaluation(mode=args.mode)
    rendered = render_markdown_report(report)
    print(rendered)
    if args.output is not None:
        out_path = args.output if args.output.is_absolute() else (PROJECT_ROOT / args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
    return 0 if report.failed_cases == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
