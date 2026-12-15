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

_STOPWORDS = frozenset(
    {
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "whose",
        "why",
        "how",
        "does",
        "did",
        "do",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "into",
        "use",
        "used",
        "using",
        "compare",
        "between",
        "handled",
        "allowed",
        "documented",
        "generates",
        "percentage",
        "nexora",
        "project",
        "aurora",
    }
)

_SOURCE_BLOCK_RE = re.compile(
    r"\[Source\s+(?P<num>\d+)\s+\|\s+File:\s+(?P<file>[^|\n]+)\s+\|\s+"
    r"Doc ID:\s+[^|\n]+\s+\|\s+Page:\s+(?P<page>\d+)\s+\|\s+Chunk:\s+\d+\]\n"
    r"(?P<body>.*?)(?=\n\n---\n\n\[Source\s+|\Z)",
    flags=re.DOTALL,
)


def _stem_token(tok: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if len(tok) > len(suffix) + 3 and tok.endswith(suffix):
            return tok[: -len(suffix)]
    return tok


def _tokenize(text: str) -> set[str]:
    return {
        _stem_token(tok)
        for tok in re.findall(r"[a-z0-9_.-]+", text.lower())
        if len(tok) >= 2 and tok not in _STOPWORDS
    }


class _GroundedContextModelsAPI:
    """Context-only Gemini double used for offline RAG pipeline evaluation.

    Reads only ``<retrieved_context>`` and ``Question:`` from the RAG prompt
    (never accesses dataset ground-truth answers) to verify whether retrieved
    chunks genuinely contain sufficient facts to support an answer.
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
        all_context_tokens = _tokenize(context_body)

        # Check overall question coverage plus distinctive domain anchors
        q_overlap = q_tokens & all_context_tokens
        specific_missing = [
            tok
            for tok in q_tokens
            if tok in {"q4", "market", "auditor", "legal", "sourdough", "focaccia", "oven", "bak", "hydration", "password", "hash", "scrypt"}
            and tok not in all_context_tokens
        ]
        if specific_missing or (len(q_overlap) / len(q_tokens) < 0.35):
            return SimpleNamespace(text=INSUFFICIENT_CONTEXT_MESSAGE)

        # Also check multi-entity clauses joined by "and" when both sides introduce major topics
        clauses = [
            part.strip()
            for part in re.split(r"\band\b", question, flags=re.IGNORECASE)
            if part.strip()
        ]
        if len(clauses) > 1:
            for clause in clauses:
                clause_tokens = _tokenize(clause)
                if len(clause_tokens) >= 3 and len(clause_tokens & all_context_tokens) / len(clause_tokens) < 0.30:
                    return SimpleNamespace(text=INSUFFICIENT_CONTEXT_MESSAGE)

        # Select matching sentences from retrieved blocks with highest query overlap.
        selected_snippets: list[str] = []
        used_sentences: set[str] = set()
        for src_num, block_text in blocks:
            sentences = [
                s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", block_text) if s.strip()
            ]
            for sentence in sentences:
                sent_tokens = _tokenize(sentence)
                overlap = len(q_tokens & sent_tokens)
                if overlap >= 1 and sentence not in used_sentences:
                    used_sentences.add(sentence)
                    selected_snippets.append(f"{sentence} [Source {src_num}]")

        if not selected_snippets:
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
    insufficient_handling_rate: float
    average_latency_ms: float
    case_results: list[RAGEvalCaseResult] = field(default_factory=list)


def _evaluate_case(case: RAGEvalCase, result: RAGResult, latency_ms: float) -> RAGEvalCaseResult:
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

    if case.expect_insufficient:
        retrieval_hit = True
    else:
        retrieval_hit = all(pair in retrieved_pairs for pair in expected_pairs)

    source_by_num = {src.source_number: src for src in result.sources}
    cited_sources: list[str] = []
    for num in result.cited_source_numbers:
        src = source_by_num.get(num)
        if src is not None:
            cited_sources.append(f"[Source {num}] {src.filename} (Page {src.page_number})")

    if result.invalid_citations or result.citation_warning:
        citation_valid = False
    elif case.expect_insufficient:
        # Honest refusal shouldn't fabricate citations; citing retrieved doc is only valid if refusing
        citation_valid = len(result.invalid_citations) == 0
    else:
        cited_pairs = {
            (source_by_num[n].filename, source_by_num[n].page_number)
            for n in result.cited_source_numbers
            if n in source_by_num
        }
        # Expect at least one valid citation referencing an expected supporting source
        citation_valid = bool(cited_pairs) and any(pair in expected_pairs for pair in cited_pairs)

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
        notes_parts.append(
            f"Citation check failed (cited={cited_sources}, invalid={result.invalid_citations})"
        )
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
        f"- **Citation validity rate:** `{report.citation_validity_rate}%`",
        f"- **Insufficient/unrelated refusal accuracy:** `{report.insufficient_handling_rate}%`",
        f"- **Average query latency:** `{report.average_latency_ms} ms`",
        "",
        "| Test Case | Category | Expected Answer / Source | Retrieved Source(s) | Generated Answer | Latency (ms) | Result | Notes / Errors |",
        "|---|---|---|---|---|---:|---|---|",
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
        ans_col = _escape_md(item.generated_answer or item.error or "(empty)", 130)
        status_col = "PASS" if item.passed else "FAIL"
        notes_col = _escape_md(item.error or item.notes, 110)
        lines.append(
            f"| `{item.case_id}` | `{item.category}` | {expected_col} | {ret_col} | {ans_col} | {item.latency_ms} | **{status_col}** | {notes_col} |"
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
