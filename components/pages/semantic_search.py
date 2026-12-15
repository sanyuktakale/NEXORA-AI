"""Semantic Search UI panel and original source document helpers (Cycle 10)."""

from __future__ import annotations

import streamlit as st

from components.layout import render_empty_state, render_summary_card
from components.navigation import navigate_to
from config.settings import get_settings
from database.sqlite_manager import DatabaseError, SQLiteManager
from database.vector_store import VectorStoreManager
from services.document_service import DocumentService, DocumentValidationError
from services.embedding_service import EmbeddingService
from services.semantic_search_service import (
    DEFAULT_MIN_SIMILARITY,
    MAX_SEARCH_QUERY_CHARS,
    MAX_SEARCH_TOP_K,
    RELEVANCE_SCORE_EXPLANATION,
    SearchResult,
    SemanticSearchError,
    SemanticSearchService,
)
from services.workspace_service import WorkspaceStatus

_SEARCH_RESULT_KEY = "nexora_semantic_search_result"
_SEARCH_ERROR_KEY = "nexora_semantic_search_error"


def _get_search_service(provided: SemanticSearchService | None) -> SemanticSearchService:
    """Return injected `SemanticSearchService` or build one from settings."""
    if provided is not None:
        return provided
    settings = get_settings()
    return SemanticSearchService(
        SQLiteManager(settings.sqlite_db_path),
        VectorStoreManager(settings.chroma_db_path),
        EmbeddingService(model_name=settings.embedding_model),
        default_top_k=settings.search_top_k,
    )


def _get_document_service(provided: DocumentService | None) -> DocumentService:
    """Return injected `DocumentService` or construct one from settings."""
    if provided is not None:
        return provided
    settings = get_settings()
    return DocumentService(
        SQLiteManager(settings.sqlite_db_path),
        settings.data_dir / "documents",
        vector_store=VectorStoreManager(settings.chroma_db_path),
    )


def render_source_document_actions(
    document_service: DocumentService,
    *,
    workspace_id: int,
    user_id: int | None = None,
    document_id: int,
    document_uid: str,
    filename: str,
    page_number: int,
    key_prefix: str,
) -> None:
    """Safely identify, inspect page text, and allow opening the original uploaded file."""
    doc_record = document_service.get_document(workspace_id, document_id, user_id=user_id)
    if doc_record is None:
        st.caption("Original file record is unavailable in the active workspace.")
        return

    st.caption(
        f"Original file: `{doc_record.filename}` | Doc ID: `{doc_record.document_uid}` "
        f"(record #{doc_record.id}) | Storage ref: `{doc_record.file_path}`"
    )

    action_cols = st.columns([1.4, 1.4, 1.2])
    with action_cols[0]:
        try:
            resolved_path = document_service.resolve_document_path(
                doc_record, user_id=user_id
            )
        except DocumentValidationError:
            resolved_path = None

        if resolved_path is not None and resolved_path.is_file():
            mime_type = (
                "application/pdf"
                if doc_record.file_type.lower() == "pdf"
                else "text/plain"
            )
            st.download_button(
                "Open / Download Original File",
                data=resolved_path.read_bytes(),
                file_name=doc_record.filename,
                mime=mime_type,
                key=f"{key_prefix}_download_{doc_record.id}",
                use_container_width=True,
            )
        else:
            st.caption("Original file not present on local disk.")

    with action_cols[1]:
        page_key = f"{key_prefix}_show_page_{doc_record.id}_{page_number}"
        show_page = st.toggle(
            f"Inspect Page {page_number}",
            key=page_key,
        )

    with action_cols[2]:
        st.button(
            "Open in My Documents",
            key=f"{key_prefix}_goto_docs_{doc_record.id}",
            on_click=navigate_to,
            args=("My Documents",),
            use_container_width=True,
        )

    if show_page:
        pages = document_service.sqlite_manager.list_document_pages(
            workspace_id, doc_record.id, user_id=user_id
        )
        matching_page = next(
            (page for page in pages if page.page_number == page_number), None
        )
        if matching_page is None:
            st.info(
                f"Extracted text for Page {page_number} of `{filename}` is unavailable."
            )
        else:
            st.caption(
                f"Extracted Page {matching_page.page_number} of `{doc_record.filename}` "
                f"({matching_page.char_count:,} chars) — Document `{document_uid}`"
            )
            st.text(matching_page.text_content)


def render_semantic_search_panel(
    status: WorkspaceStatus,
    search_service: SemanticSearchService | None = None,
    document_service: DocumentService | None = None,
) -> None:
    """Render standalone semantic search UI separated from RAG generation."""
    if status.workspace_id is None or status.user_id is None:
        st.error("Authentication required. Please sign in to run Semantic Search.")
        return

    workspace_id = status.workspace_id
    user_id = status.user_id
    service = _get_search_service(search_service)
    doc_service = _get_document_service(document_service)

    try:
        searchable_docs = service.list_searchable_documents(
            workspace_id, user_id=user_id
        )
        total_vectors = service.get_workspace_vector_count(
            workspace_id, user_id=user_id
        )
    except Exception as exc:
        st.error(f"Could not inspect indexed documents for semantic search: {exc}")
        return

    scope_options: list[tuple[str, int | None]] = [
        ("All indexed documents in workspace", None)
    ]
    for doc in searchable_docs:
        scope_options.append(
            (
                f"{doc.filename} ({doc.vector_chunk_count} chunk(s)) [{doc.document_uid}]",
                doc.id,
            )
        )

    metric_cols = st.columns(3)
    with metric_cols[0]:
        render_summary_card(
            label="Searchable Documents",
            value=f"{len(searchable_docs)} doc(s)",
            delta=f"{total_vectors} indexed chunk(s)",
            caption="Only processed and vector-indexed PDFs are searchable here.",
        )
    with metric_cols[1]:
        render_summary_card(
            label="Query Embedding Model",
            value=service.embedding_model,
            delta="Standalone vector search",
            caption="Runs locally without Gemini API calls.",
        )
    with metric_cols[2]:
        render_summary_card(
            label="Indexing & Scope Rules",
            value="Workspace / Doc",
            delta="No OCR on scanned PDFs",
            caption="TXT indexing is not enabled; scores are relative cosine similarities.",
        )

    if total_vectors == 0:
        render_empty_state(
            title="No Indexed Vectors to Search Yet",
            message=(
                "Semantic search queries the ChromaDB collection created in Cycle 8. "
                "Upload a text PDF in My Documents, run Process Document, and click "
                "Index Vectors first."
            ),
            next_step="My Documents -> Process Document -> Index Vectors",
        )

    with st.container(border=True):
        st.markdown("#### Semantic Vector Search")
        st.caption(
            "Search your indexed PDF passages by meaning using natural-language queries, "
            "independent of Gemini RAG generation."
        )
        ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([2, 1, 1])
        with ctrl_col1:
            selected_scope_label = st.selectbox(
                "Search Scope",
                options=[label for label, _ in scope_options],
                index=0,
                key="semantic_search_scope_select",
            )
            selected_doc_id = dict(scope_options).get(selected_scope_label)
        with ctrl_col2:
            top_k = st.slider(
                "Max Results (Top-K)",
                min_value=1,
                max_value=MAX_SEARCH_TOP_K,
                value=service.default_top_k,
                key="semantic_search_top_k",
            )
        with ctrl_col3:
            default_thresh = (
                service.default_min_similarity
                if service.default_min_similarity is not None
                else DEFAULT_MIN_SIMILARITY
            )
            min_similarity = st.slider(
                "Min Cosine Similarity",
                min_value=0.0,
                max_value=0.90,
                value=float(default_thresh),
                step=0.05,
                key="semantic_search_min_similarity",
            )

        with st.expander("How Relevance Scores & Indexing Requirements Work"):
            st.write(RELEVANCE_SCORE_EXPLANATION)
            st.write(
                "- **Indexing requirement:** PDFs must first be processed with `pypdf` and "
                "indexed into ChromaDB on **My Documents**.\n"
                "- **Limitations:** Scanned image-only PDFs without OCR (`no_text`) and "
                "unindexed `.txt` files are not included in ChromaDB search."
            )

        with st.form("semantic_search_form", clear_on_submit=False):
            query = st.text_input(
                "Search Query",
                max_chars=MAX_SEARCH_QUERY_CHARS,
                placeholder="e.g., local SQLite database persistence architecture",
                key="semantic_search_query_input",
            )
            btn_col1, btn_col2 = st.columns([3, 1])
            with btn_col1:
                submitted = st.form_submit_button(
                    "Search Documents",
                    type="primary",
                    use_container_width=True,
                )
            with btn_col2:
                cleared = st.form_submit_button(
                    "Clear Search",
                    use_container_width=True,
                )

    if cleared:
        st.session_state.pop(_SEARCH_RESULT_KEY, None)
        st.session_state.pop(_SEARCH_ERROR_KEY, None)
        st.rerun()

    if submitted:
        st.session_state.pop(_SEARCH_RESULT_KEY, None)
        st.session_state.pop(_SEARCH_ERROR_KEY, None)
        try:
            with st.spinner("Embedding query and searching ChromaDB vectors..."):
                result = service.search(
                    workspace_id=workspace_id,
                    query=query,
                    user_id=user_id,
                    document_id=selected_doc_id,
                    top_k=int(top_k),
                    min_similarity=float(min_similarity),
                )
            st.session_state[_SEARCH_RESULT_KEY] = result
        except (SemanticSearchError, DatabaseError) as exc:
            st.session_state[_SEARCH_ERROR_KEY] = str(exc)

    last_error = st.session_state.get(_SEARCH_ERROR_KEY)
    if last_error:
        st.error(str(last_error))

    last_result = st.session_state.get(_SEARCH_RESULT_KEY)
    if isinstance(last_result, SearchResult):
        st.markdown(f"#### Search Results ({last_result.returned_count})")
        st.caption(
            f"Scope: {last_result.scope_label} | Query model: `{last_result.embedding_model}` | "
            f"Time: {last_result.duration_ms:.1f} ms"
        )
        if not last_result.matches:
            st.info(last_result.status_message or "No matching document passages were found.")
            return

        st.caption(last_result.relevance_guide)
        for match in last_result.matches:
            with st.container(border=True):
                st.markdown(
                    f"**#{match.rank} — {match.document_name}** "
                    f"(Page {match.page_number}, Chunk #{match.chunk_index})"
                )
                st.caption(
                    f"Cosine Similarity: `{match.relevance_score:.3f}` "
                    f"(cosine distance: `{match.cosine_distance:.3f}`) | "
                    f"Document ID: `{match.document_uid}` (#{match.document_id}) | "
                    f"Chunk ID: `{match.chunk_id}`"
                )
                if match.vector_status == "stale":
                    st.warning(
                        f"'{match.document_name}' has updated PDF text that has not been "
                        "re-indexed yet."
                    )
                st.write(match.excerpt)
                with st.expander(
                    f"Full Matching Chunk & Source Document (#{match.rank} — {match.chunk_id})"
                ):
                    st.text(match.full_chunk_text)
                    render_source_document_actions(
                        doc_service,
                        workspace_id=workspace_id,
                        user_id=user_id,
                        document_id=match.document_id,
                        document_uid=match.document_uid,
                        filename=match.document_name,
                        page_number=match.page_number,
                        key_prefix=f"search_r{match.rank}_{match.chunk_id}",
                    )
