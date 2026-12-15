"""Shared pure-Python scope validation and excerpt helpers for retrieval services."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import re

from database.sqlite_manager import DocumentRecord, SQLiteManager
from database.vector_store import VectorStoreError, VectorStoreManager

_WORD_RE = re.compile(r"[A-Za-z0-9_]{2,}")


@dataclass(frozen=True)
class RetrievalScope:
    """Validated workspace or document-subset filter for ChromaDB queries."""

    scope_type: str
    scope_label: str
    scoped_document_ids: list[int]
    scoped_document_uids: list[str]
    documents_by_uid: dict[str, DocumentRecord]
    empty_reason: str | None = None


def resolve_document_scope(
    sqlite_manager: SQLiteManager,
    vector_store: VectorStoreManager,
    workspace_id: int,
    *,
    user_id: int | None = None,
    document_id: int | None = None,
    document_ids: Sequence[int] | None = None,
    validation_error_cls: type[Exception] = ValueError,
    storage_error_cls: type[Exception] = RuntimeError,
) -> RetrievalScope:
    """Validate requested user/workspace/document filters without overstating coverage."""
    if not isinstance(workspace_id, int) or workspace_id <= 0:
        raise validation_error_cls("A valid workspace ID is required.")

    requested_ids: list[int] = []
    if document_id is not None:
        requested_ids.append(document_id)
    if document_ids is not None:
        requested_ids.extend(document_ids)

    unique_ids: list[int] = []
    for raw_id in requested_ids:
        if isinstance(raw_id, bool) or not isinstance(raw_id, int) or raw_id <= 0:
            raise validation_error_cls("Selected document IDs must be positive integers.")
        if raw_id not in unique_ids:
            unique_ids.append(raw_id)

    all_workspace_docs = sqlite_manager.list_documents(workspace_id, user_id=user_id)
    docs_by_uid = {doc.document_uid: doc for doc in all_workspace_docs}

    if not unique_ids:
        try:
            workspace_vectors = vector_store.count_workspace_vectors(
                workspace_id, user_id=user_id
            )
        except VectorStoreError as exc:
            raise storage_error_cls(
                f"Unable to inspect ChromaDB vector storage: {exc}"
            ) from exc
        scope_label = "All indexed documents in active workspace"
        if workspace_vectors == 0 or not all_workspace_docs:
            return RetrievalScope(
                scope_type="workspace",
                scope_label=scope_label,
                scoped_document_ids=[],
                scoped_document_uids=[],
                documents_by_uid=docs_by_uid,
                empty_reason=(
                    "No indexed document vectors exist in this workspace yet. "
                    "Upload, process, and index a PDF in My Documents first."
                ),
            )
        return RetrievalScope(
            scope_type="workspace",
            scope_label=scope_label,
            scoped_document_ids=[],
            scoped_document_uids=[],
            documents_by_uid=docs_by_uid,
            empty_reason=None,
        )

    selected_docs: list[DocumentRecord] = []
    for doc_id in unique_ids:
        doc = sqlite_manager.get_document_by_id(workspace_id, doc_id, user_id=user_id)
        if doc is None:
            raise validation_error_cls(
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
        return RetrievalScope(
            scope_type="document",
            scope_label=scope_label,
            scoped_document_ids=[doc.id for doc in selected_docs],
            scoped_document_uids=[doc.document_uid for doc in selected_docs],
            documents_by_uid={doc.document_uid: doc for doc in selected_docs},
            empty_reason=(
                f"No indexed vectors were found for the selected scope ({filenames}). "
                "Process and index the selected document(s) in My Documents first."
            ),
        )

    return RetrievalScope(
        scope_type="document",
        scope_label=scope_label,
        scoped_document_ids=[doc.id for doc in selected_docs],
        scoped_document_uids=[doc.document_uid for doc in indexed_docs],
        documents_by_uid={doc.document_uid: doc for doc in selected_docs},
        empty_reason=None,
    )


def make_focused_excerpt(
    text: str,
    *,
    query: str = "",
    limit: int = 280,
) -> str:
    """Return a clean bounded excerpt centered near matching query words when available."""
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact

    lower_text = compact.lower()
    query_terms = [
        token.lower()
        for token in _WORD_RE.findall(query)
        if len(token) >= 3
    ]
    match_pos = -1
    for term in query_terms:
        idx = lower_text.find(term)
        if idx != -1 and (match_pos == -1 or idx < match_pos):
            match_pos = idx

    if match_pos <= limit // 2:
        snippet = compact[: limit - 3].rstrip()
        return f"{snippet}..."

    start = max(0, match_pos - (limit // 3))
    if start > 0:
        space_idx = compact.find(" ", start)
        if space_idx != -1 and space_idx < match_pos:
            start = space_idx + 1
    end = min(len(compact), start + limit - 6)
    if end < len(compact):
        last_space = compact.rfind(" ", start + 20, end)
        if last_space != -1:
            end = last_space
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(compact) else ""
    return f"{prefix}{compact[start:end].strip()}{suffix}"
