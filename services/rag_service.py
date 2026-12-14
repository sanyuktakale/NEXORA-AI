"""Retrieval-Augmented Generation (RAG) orchestration service for NEXORA AI (Cycle 9)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from database.sqlite_manager import DocumentRecord, SQLiteManager
from database.vector_store import RetrievedChunk, VectorStoreError, VectorStoreManager
from services.ai_service import (
    AIService,
    AIServiceError,
)
from services.embedding_service import EmbeddingError, EmbeddingService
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


def _make_snippet(text: str, limit: int = 240) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3].rstrip() + "..."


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

    def list_indexed_documents(self, workspace_id: int) -> list[DocumentRecord]:
        """Return documents in `workspace_id` that currently have ChromaDB vectors."""
        if workspace_id <= 0:
            return []
        docs = self._sqlite_manager.list_documents(workspace_id)
        return [
            doc
            for doc in docs
            if doc.vector_status in {"indexed", "stale"} and doc.vector_chunk_count > 0
        ]

    def get_workspace_vector_count(self, workspace_id: int) -> int:
        """Return total stored ChromaDB vectors in `workspace_id` safely."""
        if workspace_id <= 0:
            return 0
        return self._vector_store.count_workspace_vectors(workspace_id)

    def _resolve_scope(
        self,
        workspace_id: int,
        document_id: int | None,
        document_ids: Sequence[int] | None,
    ) -> tuple[str, str, list[int], list[str], str | None]:
        """Validate scope and determine target document UIDs without overstating coverage."""
        requested_ids: list[int] = []
        if document_id is not None:
            requested_ids.append(document_id)
        if document_ids is not None:
            requested_ids.extend(document_ids)

        unique_ids: list[int] = []
        for raw_id in requested_ids:
            if not isinstance(raw_id, int) or raw_id <= 0:
                raise RAGValidationError("Selected document IDs must be positive integers.")
            if raw_id not in unique_ids:
                unique_ids.append(raw_id)

        if not unique_ids:
            try:
                workspace_vectors = self._vector_store.count_workspace_vectors(workspace_id)
            except VectorStoreError as exc:
                raise RAGRetrievalError(
                    f"Unable to inspect ChromaDB vector storage: {exc}"
                ) from exc
            scope_label = "All indexed documents in active workspace"
            if workspace_vectors == 0:
                return (
                    "workspace",
                    scope_label,
                    [],
                    [],
                    "No indexed document vectors exist in this workspace yet. "
                    "Upload, process, and index a PDF in My Documents first.",
                )
            return ("workspace", scope_label, [], [], None)

        selected_docs: list[DocumentRecord] = []
        for doc_id in unique_ids:
            doc = self._sqlite_manager.get_document_by_id(workspace_id, doc_id)
            if doc is None:
                raise RAGValidationError(
                    "One or more selected documents were not found in the active workspace."
                )
            selected_docs.append(doc)

        filenames = ", ".join(doc.filename for doc in selected_docs)
        scope_label = (
            f"Restricted to selected document: {selected_docs[0].filename}"
            if len(selected_docs) == 1
            else f"Restricted to {len(selected_docs)} selected documents: {filenames}"
        )
        indexed_docs = [
            doc
            for doc in selected_docs
            if doc.vector_status in {"indexed", "stale"} and doc.vector_chunk_count > 0
        ]
        if not indexed_docs:
            return (
                "document",
                scope_label,
                [doc.id for doc in selected_docs],
                [doc.document_uid for doc in selected_docs],
                (
                    f"No indexed vectors were found for the selected scope ({filenames}). "
                    "Process and index the selected document(s) in My Documents first."
                ),
            )

        return (
            "document",
            scope_label,
            [doc.id for doc in selected_docs],
            [doc.document_uid for doc in indexed_docs],
            None,
        )

    def _build_context_and_sources(
        self,
        retrieved: Sequence[RetrievedChunk],
    ) -> tuple[str, list[RAGSource], int]:
        """Format retrieved chunks within the character budget and extract source metadata."""
        blocks: list[str] = []
        sources: list[RAGSource] = []
        used_chars = 0

        for idx, chunk in enumerate(retrieved, start=1):
            remaining = self._max_context_chars - used_chars
            if remaining <= 0:
                break

            chunk_text = chunk.text.strip()
            if not chunk_text:
                continue

            if len(chunk_text) > remaining:
                if idx == 1:
                    chunk_text = chunk_text[:remaining].rstrip()
                else:
                    break

            header = (
                f"[Source {len(sources) + 1} | File: {chunk.filename} | "
                f"Doc ID: {chunk.document_uid} | Page: {chunk.page_number} | "
                f"Chunk: {chunk.chunk_index}]"
            )
            blocks.append(f"{header}\n{chunk_text}")
            used_chars += len(chunk_text)
            sources.append(
                RAGSource(
                    source_number=len(sources) + 1,
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    document_uid=chunk.document_uid,
                    filename=chunk.filename,
                    page_number=chunk.page_number,
                    chunk_index=chunk.chunk_index,
                    similarity_score=chunk.similarity_score,
                    snippet=_make_snippet(chunk_text),
                    text=chunk_text,
                    char_count=len(chunk_text),
                    embedding_model=chunk.embedding_model,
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

        (
            scope_type,
            scope_label,
            scoped_doc_ids,
            target_uids,
            empty_scope_reason,
        ) = self._resolve_scope(workspace_id, document_id, document_ids)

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

        context_text, sources, context_chars = self._build_context_and_sources(retrieved)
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
        insufficient = _looks_insufficient(answer_text)
        LOGGER.info(
            "Completed RAG query (scope=%s, sources=%d, context_chars=%d, insufficient=%s).",
            scope_type,
            len(sources),
            context_chars,
            insufficient,
        )
        return RAGResult(
            question=clean_question,
            answer=answer_text,
            sources=sources,
            scope_type=scope_type,
            scope_label=scope_label,
            scoped_document_ids=scoped_doc_ids,
            scoped_document_uids=(
                target_uids
                if scope_type == "document"
                else list(dict.fromkeys(src.document_uid for src in sources))
            ),
            top_k=effective_top_k,
            retrieved_count=len(sources),
            context_char_count=context_chars,
            model=chat_response.model,
            has_context=True,
            insufficient_context=insufficient,
        )
