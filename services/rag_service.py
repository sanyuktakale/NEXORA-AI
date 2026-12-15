"""Retrieval-Augmented Generation (RAG) orchestration service for NEXORA AI (Cycle 9)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
import re
from typing import Final

from database.sqlite_manager import DocumentRecord, SQLiteManager
from database.vector_store import RetrievedChunk, VectorStoreError, VectorStoreManager
from services.ai_service import (
    AIService,
    AIServiceError,
)
from services.embedding_service import EmbeddingError, EmbeddingService
from services.retrieval_helpers import (
    make_focused_excerpt,
    resolve_document_scope,
)
from utils.helpers import get_logger

LOGGER = get_logger("nexora.services.rag")

DEFAULT_RAG_TOP_K: Final[int] = 5
MAX_RAG_TOP_K: Final[int] = 12
MAX_RAG_QUESTION_CHARS: Final[int] = 1500
MAX_RAG_CONTEXT_CHARS: Final[int] = 6000
DEFAULT_RAG_MAX_OUTPUT_TOKENS: Final[int] = 768
DEFAULT_RAG_TEMPERATURE: Final[float] = 0.2

INSUFFICIENT_CONTEXT_MESSAGE: Final[str] = (
    "The selected documents do not contain enough information to answer this question."
)

RAG_SYSTEM_INSTRUCTION: Final[str] = (
    "You are NEXORA AI's grounded document question-answering assistant. "
    "Answer the user's question strictly using ONLY the excerpts inside <retrieved_context>. "
    "Never use outside assumptions or invent facts, citations, filenames, or page numbers. "
    "Only reference source numbers, filenames, and page numbers that explicitly appear in "
    "<retrieved_context> (for example: `[Source 1]` or `filename, Page 2`). "
    "If the retrieved excerpts do not contain enough information to answer the question, "
    "say clearly: 'The selected documents do not contain enough information to answer this "
    "question.' Do not guess or fabricate missing details. "
    "When a restricted document scope is specified, never claim you searched all workspace documents."
)


class RAGError(Exception):
    """Base error raised by the Cycle 9 RAG pipeline."""


class RAGValidationError(RAGError):
    """Raised when the user question, top-k, or document scope is invalid."""


class RAGRetrievalError(RAGError):
    """Raised when query embedding or ChromaDB retrieval fails."""


@dataclass(frozen=True)
class RAGSource:
    """Source metadata for a single retrieved chunk returned separately from the answer."""

    source_number: int
    chunk_id: str
    document_id: int
    document_uid: str
    filename: str
    page_number: int
    chunk_index: int
    similarity_score: float
    snippet: str
    text: str
    char_count: int
    embedding_model: str
    citation_label: str = ""
    cited_in_answer: bool = False
    verified_chunk: bool = True
    file_path: str = ""


@dataclass(frozen=True)
class RAGResult:
    """Structured RAG response separating generated answer text from retrieved sources."""

    question: str
    answer: str
    sources: list[RAGSource]
    scope_type: str
    scope_label: str
    scoped_document_ids: list[int]
    scoped_document_uids: list[str]
    top_k: int
    retrieved_count: int
    context_char_count: int
    model: str
    has_context: bool
    insufficient_context: bool
    cited_source_numbers: list[int] = field(default_factory=list)
    invalid_citations: list[int] = field(default_factory=list)
    citation_warning: str = ""


_SOURCE_CITATION_RE = re.compile(
    r"\[Source[ \t]+(\d+)(?:[ \t]*\]|[ \t]*\|[ \t]*[^\]\r\n\s][^\]\r\n]*\])",
    flags=re.IGNORECASE,
)


def _verify_answer_citations(
    answer_text: str,
    sources: list[RAGSource],
) -> tuple[str, list[RAGSource], list[int], list[int], str]:
    """Validate answer source numbers against retrieved chunks without trusting LLM metadata."""
    max_source = len(sources)
    valid_nums: list[int] = []
    invalid_nums: list[int] = []

    for match in _SOURCE_CITATION_RE.finditer(answer_text):
        num = int(match.group(1))
        if 1 <= num <= max_source:
            if num not in valid_nums:
                valid_nums.append(num)
        elif num not in invalid_nums:
            invalid_nums.append(num)

    cleaned_answer = answer_text
    warning = ""
    if invalid_nums:
        def _replace_invalid(m: re.Match[str]) -> str:
            idx = int(m.group(1))
            if 1 <= idx <= max_source:
                return m.group(0)
            return "[unverified source removed]"

        cleaned_answer = _SOURCE_CITATION_RE.sub(_replace_invalid, answer_text).strip()
        removed_labels = ", ".join(f"[Source {num}]" for num in invalid_nums)
        warning = (
            f"Removed unverified citation reference(s) ({removed_labels}) that did not "
            "correspond to any retrieved ChromaDB chunk."
        )

    valid_set = set(valid_nums)
    updated_sources = [
        replace(src, cited_in_answer=(src.source_number in valid_set))
        for src in sources
    ]
    return cleaned_answer, updated_sources, valid_nums, invalid_nums, warning


def _looks_insufficient(answer_text: str) -> bool:
    lower = answer_text.lower()
    markers = (
        "do not contain enough information",
        "does not contain enough information",
        "don't contain enough information",
        "doesn't contain enough information",
        "not enough information in the",
        "cannot answer from the provided",
        "not mentioned in the provided",
    )
    return any(marker in lower for marker in markers)


class RAGService:
    """Pure-Python RAG service connecting embeddings, ChromaDB, and Gemini."""

    def __init__(
        self,
        sqlite_manager: SQLiteManager,
        vector_store: VectorStoreManager,
        embedding_service: EmbeddingService,
        ai_service: AIService,
        *,
        default_top_k: int = DEFAULT_RAG_TOP_K,
        max_context_chars: int = MAX_RAG_CONTEXT_CHARS,
        max_output_tokens: int = DEFAULT_RAG_MAX_OUTPUT_TOKENS,
        temperature: float = DEFAULT_RAG_TEMPERATURE,
    ) -> None:
        if not isinstance(default_top_k, int) or not (1 <= default_top_k <= MAX_RAG_TOP_K):
            raise ValueError(
                f"default_top_k must be between 1 and {MAX_RAG_TOP_K}."
            )
        if not isinstance(max_context_chars, int) or max_context_chars < 200:
            raise ValueError("max_context_chars must be at least 200.")
        if not isinstance(max_output_tokens, int) or max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be a positive integer.")
        self._sqlite_manager = sqlite_manager
        self._vector_store = vector_store
        self._embedding_service = embedding_service
        self._ai_service = ai_service
        self._default_top_k = default_top_k
        self._max_context_chars = max_context_chars
        self._max_output_tokens = max_output_tokens
        self._temperature = float(temperature)

    @property
    def default_top_k(self) -> int:
        """Return the configured default number of retrieved chunks per query."""
        return self._default_top_k

    @property
    def max_context_chars(self) -> int:
        """Return the maximum character budget reserved for retrieved context."""
        return self._max_context_chars

    @property
    def embedding_model(self) -> str:
        """Return the embedding model identifier shared with document indexing."""
        return self._embedding_service.model_name

    @property
    def is_ai_configured(self) -> bool:
        """Return True when Gemini API credentials are configured."""
        return self._ai_service.is_configured

    @property
    def ai_model_name(self) -> str:
        """Return the configured Gemini model identifier."""
        return self._ai_service.model_name

    def list_indexed_documents(
        self, workspace_id: int, *, user_id: int | None = None
    ) -> list[DocumentRecord]:
        """Return documents in `workspace_id` that currently have ChromaDB vectors."""
        if workspace_id <= 0:
            return []
        docs = self._sqlite_manager.list_documents(workspace_id, user_id=user_id)
        return [
            doc
            for doc in docs
            if doc.vector_status in {"indexed", "stale"} and doc.vector_chunk_count > 0
        ]

    def get_workspace_vector_count(
        self, workspace_id: int, *, user_id: int | None = None
    ) -> int:
        """Return total stored ChromaDB vectors in `workspace_id` safely."""
        if workspace_id <= 0:
            return 0
        return self._vector_store.count_workspace_vectors(workspace_id, user_id=user_id)

    def _build_context_and_sources(
        self,
        retrieved: Sequence[RetrievedChunk],
        *,
        question: str = "",
        docs_by_uid: dict[str, DocumentRecord] | None = None,
        strict_ownership: bool = False,
    ) -> tuple[str, list[RAGSource], int]:
        """Format retrieved chunks within the character budget and verify source metadata."""
        blocks: list[str] = []
        sources: list[RAGSource] = []
        used_chars = 0
        lookup = docs_by_uid or {}

        for idx, chunk in enumerate(retrieved, start=1):
            remaining = self._max_context_chars - used_chars
            if remaining <= 0:
                break

            doc_record = lookup.get(chunk.document_uid)
            if strict_ownership and doc_record is None:
                continue

            chunk_text = chunk.text.strip()
            if not chunk_text:
                continue

            if len(chunk_text) > remaining:
                if idx == 1:
                    chunk_text = chunk_text[:remaining].rstrip()
                else:
                    break

            filename = doc_record.filename if doc_record is not None else chunk.filename
            doc_id = doc_record.id if doc_record is not None else chunk.document_id
            file_path = doc_record.file_path if doc_record is not None else ""
            verified = bool(chunk.chunk_id and chunk.document_uid and chunk.page_number > 0)

            source_num = len(sources) + 1
            citation_label = (
                f"[Source {source_num}] {filename} — Page {chunk.page_number}, "
                f"Chunk #{chunk.chunk_index}"
            )
            header = (
                f"[Source {source_num} | File: {filename} | "
                f"Doc ID: {chunk.document_uid} | Page: {chunk.page_number} | "
                f"Chunk: {chunk.chunk_index}]"
            )
            blocks.append(f"{header}\n{chunk_text}")
            used_chars += len(chunk_text)
            sources.append(
                RAGSource(
                    source_number=source_num,
                    chunk_id=chunk.chunk_id,
                    document_id=doc_id,
                    document_uid=chunk.document_uid,
                    filename=filename,
                    page_number=chunk.page_number,
                    chunk_index=chunk.chunk_index,
                    similarity_score=chunk.similarity_score,
                    snippet=make_focused_excerpt(chunk_text, query=question, limit=240),
                    text=chunk_text,
                    char_count=len(chunk_text),
                    embedding_model=chunk.embedding_model,
                    citation_label=citation_label,
                    cited_in_answer=False,
                    verified_chunk=verified,
                    file_path=file_path,
                )
            )

        return "\n\n---\n\n".join(blocks), sources, used_chars

    def _build_prompt(
        self,
        question: str,
        context_text: str,
        *,
        scope_label: str,
    ) -> str:
        """Construct the grounded RAG prompt sent to Gemini."""
        return (
            f"Search Scope: {scope_label}\n\n"
            f"<retrieved_context>\n{context_text}\n</retrieved_context>\n\n"
            f"Question: {question}\n\n"
            "Instructions:\n"
            "- Answer only from <retrieved_context>.\n"
            "- Cite only exact Source numbers, filenames, and page numbers shown above.\n"
            f"- If the excerpts lack sufficient information, reply with: "
            f"'{INSUFFICIENT_CONTEXT_MESSAGE}'"
        )

    def ask_question(
        self,
        workspace_id: int,
        question: str,
        *,
        user_id: int | None = None,
        document_id: int | None = None,
        document_ids: Sequence[int] | None = None,
        top_k: int | None = None,
    ) -> RAGResult:
        """Embed `question`, retrieve top-k chunks from ChromaDB, and answer via Gemini."""
        if not isinstance(workspace_id, int) or workspace_id <= 0:
            raise RAGValidationError("A valid workspace ID is required.")
        if not isinstance(question, str) or not question.strip():
            raise RAGValidationError("Please enter a question before searching.")

        clean_question = question.strip()
        if len(clean_question) > MAX_RAG_QUESTION_CHARS:
            raise RAGValidationError(
                f"Question is too long ({len(clean_question)} characters). "
                f"Please keep questions under {MAX_RAG_QUESTION_CHARS} characters."
            )

        effective_top_k = self._default_top_k if top_k is None else top_k
        if not isinstance(effective_top_k, int) or not (1 <= effective_top_k <= MAX_RAG_TOP_K):
            raise RAGValidationError(
                f"top_k must be an integer between 1 and {MAX_RAG_TOP_K}."
            )

        scope = resolve_document_scope(
            self._sqlite_manager,
            self._vector_store,
            workspace_id,
            user_id=user_id,
            document_id=document_id,
            document_ids=document_ids,
            validation_error_cls=RAGValidationError,
            storage_error_cls=RAGRetrievalError,
        )
        scope_type = scope.scope_type
        scope_label = scope.scope_label
        scoped_doc_ids = scope.scoped_document_ids
        target_uids = scope.scoped_document_uids
        empty_scope_reason = scope.empty_reason

        if empty_scope_reason is not None:
            return RAGResult(
                question=clean_question,
                answer=empty_scope_reason,
                sources=[],
                scope_type=scope_type,
                scope_label=scope_label,
                scoped_document_ids=scoped_doc_ids,
                scoped_document_uids=target_uids,
                top_k=effective_top_k,
                retrieved_count=0,
                context_char_count=0,
                model=self._ai_service.model_name,
                has_context=False,
                insufficient_context=True,
            )

        try:
            query_embedding = self._embedding_service.embed_text(clean_question)
        except EmbeddingError as exc:
            LOGGER.warning("RAG query embedding failed (%s)", type(exc).__name__)
            raise RAGRetrievalError(f"Failed to embed question: {exc}") from exc

        try:
            retrieved = self._vector_store.query_similar_chunks(
                query_embedding,
                workspace_id=workspace_id,
                user_id=user_id,
                top_k=effective_top_k,
                document_uids=target_uids if scope_type == "document" else None,
            )
        except VectorStoreError as exc:
            LOGGER.warning("RAG vector retrieval failed (%s)", type(exc).__name__)
            raise RAGRetrievalError(f"Failed to retrieve document chunks: {exc}") from exc

        if not retrieved:
            return RAGResult(
                question=clean_question,
                answer=(
                    f"{INSUFFICIENT_CONTEXT_MESSAGE} No matching document chunks were "
                    "found in ChromaDB for the selected scope."
                ),
                sources=[],
                scope_type=scope_type,
                scope_label=scope_label,
                scoped_document_ids=scoped_doc_ids,
                scoped_document_uids=target_uids,
                top_k=effective_top_k,
                retrieved_count=0,
                context_char_count=0,
                model=self._ai_service.model_name,
                has_context=False,
                insufficient_context=True,
            )

        context_text, sources, context_chars = self._build_context_and_sources(
            retrieved,
            question=clean_question,
            docs_by_uid=scope.documents_by_uid,
            strict_ownership=(user_id is not None),
        )
        if not sources:
            return RAGResult(
                question=clean_question,
                answer=INSUFFICIENT_CONTEXT_MESSAGE,
                sources=[],
                scope_type=scope_type,
                scope_label=scope_label,
                scoped_document_ids=scoped_doc_ids,
                scoped_document_uids=target_uids,
                top_k=effective_top_k,
                retrieved_count=0,
                context_char_count=0,
                model=self._ai_service.model_name,
                has_context=False,
                insufficient_context=True,
            )

        prompt = self._build_prompt(
            clean_question,
            context_text,
            scope_label=scope_label,
        )
        # Delegate to AIService so missing-key, quota, and 404 fallback stay centralized.
        try:
            chat_response = self._ai_service.generate_grounded_response(
                prompt,
                system_instruction=RAG_SYSTEM_INSTRUCTION,
                max_output_tokens=self._max_output_tokens,
                temperature=self._temperature,
            )
        except AIServiceError:
            raise

        answer_text = chat_response.text.strip()
        (
            verified_answer,
            verified_sources,
            cited_nums,
            invalid_nums,
            citation_warning,
        ) = _verify_answer_citations(answer_text, sources)
        insufficient = _looks_insufficient(verified_answer)
        LOGGER.info(
            "Completed RAG query (scope=%s, sources=%d, cited=%d, context_chars=%d, insufficient=%s).",
            scope_type,
            len(verified_sources),
            len(cited_nums),
            context_chars,
            insufficient,
        )
        return RAGResult(
            question=clean_question,
            answer=verified_answer,
            sources=verified_sources,
            scope_type=scope_type,
            scope_label=scope_label,
            scoped_document_ids=scoped_doc_ids,
            scoped_document_uids=(
                target_uids
                if scope_type == "document"
                else list(dict.fromkeys(src.document_uid for src in verified_sources))
            ),
            top_k=effective_top_k,
            retrieved_count=len(verified_sources),
            context_char_count=context_chars,
            model=chat_response.model,
            has_context=True,
            insufficient_context=insufficient,
            cited_source_numbers=cited_nums,
            invalid_citations=invalid_nums,
            citation_warning=citation_warning,
        )
