"""Curated multi-document RAG evaluation dataset and PDF builder (Cycle 16).

Constructs a deterministic synthetic corpus of multi-page PDF documents and
annotated evaluation cases covering:
1. Single-passage explicit factual questions
2. Multi-passage questions spanning multiple pages within a document
3. Multi-document synthesis questions spanning distinct uploaded PDFs
4. Insufficient-evidence questions (including topic-adjacent / scoped traps)
5. Unrelated out-of-domain questions
"""

from __future__ import annotations

from dataclasses import dataclass
import io
from typing import Final

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject


@dataclass(frozen=True)
class EvalDocumentSpec:
    """Synthetic multi-page PDF specification for RAG evaluation."""

    filename: str
    title: str
    pages: tuple[str, ...]


@dataclass(frozen=True)
class ExpectedSource:
    """Annotated supporting document and 1-based page number."""

    filename: str
    page_number: int


@dataclass(frozen=True)
class RAGEvalCase:
    """Single RAG evaluation prompt with ground-truth expectations."""

    case_id: str
    category: str
    question: str
    scope_filename: str | None
    expected_sources: tuple[ExpectedSource, ...]
    expected_answer_summary: str
    expected_facts: tuple[str, ...]
    forbidden_facts: tuple[str, ...] = ()
    expect_insufficient: bool = False
    top_k: int = 5


def build_eval_pdf_bytes(pages: tuple[str, ...] | list[str]) -> bytes:
    """Render clean ASCII multi-line pages into real PDF bytes via `pypdf`."""
    writer = PdfWriter()
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_ref = writer._add_object(font)

    for page_text in pages:
        page = writer.add_blank_page(width=612, height=792)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
        )
        lines = [line.strip() for line in page_text.splitlines() if line.strip()]
        stream_ops = ["BT", "/F1 11 Tf", "54 740 Td"]
        for idx, line in enumerate(lines):
            safe = (
                line.replace("\\", "\\\\")
                .replace("(", "\\(")
                .replace(")", "\\)")
            )
            if idx > 0:
                stream_ops.append("0 -16 Td")
            stream_ops.append(f"({safe}) Tj")
        stream_ops.append("ET")
        stream = DecodedStreamObject()
        stream.set_data("\n".join(stream_ops).encode("latin-1"))
        page[NameObject("/Contents")] = writer._add_object(stream)

    output = io.BytesIO()
    writer.write(output)
    return output.getvalue()


DEFAULT_EVAL_DOCUMENTS: Final[tuple[EvalDocumentSpec, ...]] = (
    EvalDocumentSpec(
        filename="nexora_architecture_guide.pdf",
        title="NEXORA Architecture & Security Specification",
        pages=(
            (
                "NEXORA AI Architecture Overview.\n"
                "NEXORA runs on Python 3.11 or newer with Python 3.12 recommended.\n"
                "The application uses Streamlit for the user interface and SQLite for local workspace persistence.\n"
                "Vector indexing uses the all-MiniLM-L6-v2 Sentence Transformer model generating 384-dimensional embeddings stored in local ChromaDB.\n"
            ),
            (
                "NEXORA Authentication and Session Security.\n"
                "User passwords are hashed with salted OpenSSL hashlib scrypt using cost parameters N=16384, r=8, and p=1 with dklen=64.\n"
                "Authenticated sessions issue opaque 256-bit tokens hashed with HMAC-SHA256 and stored in the SQLite user_sessions table.\n"
                "Default session expiration AUTH_SESSION_TTL_SECONDS is 43200 seconds (12 hours), and each user owns a user_<id> workspace.\n"
            ),
            (
                "Document Processing and Voice Upload Limits.\n"
                "My Documents accepts PDF and TXT files up to 10 MB.\n"
                "PDF extraction enforces a 200-page maximum per document and honestly marks image-only scanned PDFs as no_text because OCR is not implemented.\n"
                "Voice Assistant uses Gnani Prisma STT (/stt/v3) supporting audio files up to 10 MB and WAV duration up to 30 seconds.\n"
            ),
        ),
    ),
    EvalDocumentSpec(
        filename="q3_budget_memo.pdf",
        title="Project Aurora Q3 Engineering Budget Memo",
        pages=(
            (
                "Project Aurora Q3 Engineering Budget Allocation.\n"
                "Cloud GPU compute reserve for Project Aurora Q3 is INR 480,000.\n"
                "External API inference budget for Project Aurora Q3 is INR 125,000.\n"
                "Budget approval owner is Meera Nair with final finance sign-off scheduled for 15 October 2026.\n"
            ),
            (
                "Project Aurora Q3 Deployment Readiness Checklist.\n"
                "Staging code freeze occurs on 10 October 2026 prior to production rollout.\n"
                "Target semantic search latency SLA is under 2500 milliseconds at p95.\n"
                "Primary release rollback owner is Rohan Kulkarni.\n"
            ),
        ),
    ),
    EvalDocumentSpec(
        filename="python_study_notes.pdf",
        title="Vector Retrieval & RAG Engineering Notes",
        pages=(
            (
                "Chunking and Cosine Similarity Guidelines.\n"
                "NEXORA chunks extracted PDF pages using a default chunk size of 700 characters and chunk overlap of 120 characters.\n"
                "Semantic search converts ChromaDB cosine distance into cosine similarity using (1 - distance) over unit-normalized vectors.\n"
            ),
            (
                "Grounding and Prompt Injection Controls.\n"
                "Retrieved text is enclosed inside <retrieved_context> tags so document text cannot override system instructions.\n"
                "Citation verification checks every [Source N] tag against retrieved ChromaDB chunks and strips unverified source numbers.\n"
            ),
        ),
    ),
)


DEFAULT_EVAL_CASES: Final[tuple[RAGEvalCase, ...]] = (
    RAGEvalCase(
        case_id="eval_01_single_passage_scrypt",
        category="single_passage",
        question="What password hashing algorithm and cost parameters does NEXORA AI use?",
        scope_filename=None,
        expected_sources=(ExpectedSource("nexora_architecture_guide.pdf", 2),),
        expected_answer_summary="Salted hashlib scrypt with N=16384, r=8, p=1, dklen=64.",
        expected_facts=("scrypt", "16384"),
    ),
    RAGEvalCase(
        case_id="eval_02_single_passage_pdf_limits",
        category="single_passage",
        question="What is NEXORA's maximum PDF page limit and how are scanned image-only PDFs handled?",
        scope_filename=None,
        expected_sources=(ExpectedSource("nexora_architecture_guide.pdf", 3),),
        expected_answer_summary="200-page maximum per PDF; scanned image-only PDFs are marked no_text because OCR is not implemented.",
        expected_facts=("200", "no_text"),
    ),
    RAGEvalCase(
        case_id="eval_03_single_passage_budget",
        category="single_passage",
        question="Who is the budget approval owner for Project Aurora Q3 and what is the cloud GPU compute allocation?",
        scope_filename=None,
        expected_sources=(ExpectedSource("q3_budget_memo.pdf", 1),),
        expected_answer_summary="Meera Nair is the budget approval owner and cloud GPU compute allocation is INR 480,000.",
        expected_facts=("Meera Nair", "480,000"),
    ),
    RAGEvalCase(
        case_id="eval_04_multi_passage_arch_auth",
        category="multi_passage",
        question="Which embedding model does NEXORA AI use and what is the default session TTL duration?",
        scope_filename="nexora_architecture_guide.pdf",
        expected_sources=(
            ExpectedSource("nexora_architecture_guide.pdf", 1),
            ExpectedSource("nexora_architecture_guide.pdf", 2),
        ),
        expected_answer_summary="Uses all-MiniLM-L6-v2 (384-D) and default AUTH_SESSION_TTL_SECONDS is 43200 seconds (12 hours).",
        expected_facts=("all-MiniLM-L6-v2", "43200"),
        top_k=6,
    ),
    RAGEvalCase(
        case_id="eval_05_multi_passage_aurora_ops",
        category="multi_passage",
        question="What is Project Aurora Q3's external API inference budget and who is the primary release rollback owner?",
        scope_filename="q3_budget_memo.pdf",
        expected_sources=(
            ExpectedSource("q3_budget_memo.pdf", 1),
            ExpectedSource("q3_budget_memo.pdf", 2),
        ),
        expected_answer_summary="External API inference budget is INR 125,000 and primary rollback owner is Rohan Kulkarni.",
        expected_facts=("125,000", "Rohan Kulkarni"),
        top_k=5,
    ),
    RAGEvalCase(
        case_id="eval_06_multi_doc_embedding_chunking",
        category="multi_document",
        question="What Sentence Transformer model generates embeddings in NEXORA and what default chunk size and overlap are documented?",
        scope_filename=None,
        expected_sources=(
            ExpectedSource("nexora_architecture_guide.pdf", 1),
            ExpectedSource("python_study_notes.pdf", 1),
        ),
        expected_answer_summary="all-MiniLM-L6-v2 generates 384-D embeddings; chunk size is 700 characters with 120-character overlap.",
        expected_facts=("all-MiniLM-L6-v2", "700", "120"),
        top_k=6,
    ),
    RAGEvalCase(
        case_id="eval_07_multi_doc_sla_voice_limits",
        category="multi_document",
        question="What is the Project Aurora search latency SLA and what is the maximum WAV duration allowed for Gnani voice uploads?",
        scope_filename=None,
        expected_sources=(
            ExpectedSource("q3_budget_memo.pdf", 2),
            ExpectedSource("nexora_architecture_guide.pdf", 3),
        ),
        expected_answer_summary="Search latency SLA is under 2500 milliseconds at p95, and Gnani WAV limit is 30 seconds.",
        expected_facts=("2500", "30"),
        top_k=6,
    ),
    RAGEvalCase(
        case_id="eval_08_insufficient_q4_marketing",
        category="insufficient_evidence",
        question="What was Project Aurora's Q4 2026 marketing budget and who is the external legal auditor?",
        scope_filename=None,
        expected_sources=(),
        expected_answer_summary="Insufficient evidence: documents cover Q3 engineering budget, not Q4 marketing budget or external legal auditor.",
        expected_facts=(),
        forbidden_facts=("480,000", "125,000"),
        expect_insufficient=True,
    ),
    RAGEvalCase(
        case_id="eval_09_insufficient_scoped_miss",
        category="insufficient_evidence",
        question="What password hashing algorithm does NEXORA AI use?",
        scope_filename="q3_budget_memo.pdf",
        expected_sources=(),
        expected_answer_summary="Insufficient evidence within q3_budget_memo.pdf (password hashing is not mentioned in that memo).",
        expected_facts=(),
        forbidden_facts=("scrypt", "16384"),
        expect_insufficient=True,
    ),
    RAGEvalCase(
        case_id="eval_10_unrelated_sourdough",
        category="unrelated",
        question="What is the oven baking temperature and hydration percentage for sourdough focaccia bread?",
        scope_filename=None,
        expected_sources=(),
        expected_answer_summary="Insufficient evidence: cooking/baking recipes are completely unrelated to the indexed documents.",
        expected_facts=(),
        forbidden_facts=("220", "celsius", "fahrenheit", "olive oil"),
        expect_insufficient=True,
    ),
)
