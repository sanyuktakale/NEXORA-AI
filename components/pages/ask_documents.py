"""Ask My Documents (RAG) workspace view for NEXORA AI (Cycle 9)."""

from __future__ import annotations

import streamlit as st

from components.layout import (
    render_empty_state,
    render_page_intro,
    render_summary_card,
)
from config.settings import get_settings
from database.sqlite_manager import DatabaseError, SQLiteManager
from database.vector_store import VectorStoreManager
from services.ai_service import AIService, AIServiceError
from services.embedding_service import EmbeddingService
from services.rag_service import (
    MAX_RAG_QUESTION_CHARS,
    MAX_RAG_TOP_K,
    RAGError,
    RAGResult,
    RAGService,
)
from services.workspace_service import WorkspaceStatus

_RAG_RESULT_KEY = "nexora_rag_last_result"
_RAG_ERROR_KEY = "nexora_rag_last_error"


def _render_scope_index_warnings(
    indexed_docs: list,
    selected_doc_id: int | None,
    active_embedding_model: str,
) -> None:
    """Warn when in-scope indexed documents are stale, unprocessed, or use another embedding model."""
    docs_in_scope = (
        [doc for doc in indexed_docs if doc.id == selected_doc_id]
        if selected_doc_id is not None
        else indexed_docs
    )
    if not docs_in_scope:
        return

    stale_names = [
        doc.filename
        for doc in docs_in_scope
        if doc.vector_status == "stale" or doc.status != "processed"
    ]
    mismatch_names = [
        doc.filename
        for doc in docs_in_scope
        if doc.embedding_model and doc.embedding_model != active_embedding_model
    ]

    if stale_names:
        st.warning(
            "Indexed vectors may be outdated for: "
            + ", ".join(stale_names)
            + ". Re-process or re-index them in My Documents for updated results."
        )
    if mismatch_names:
        st.warning(
            "Embedding model mismatch for: "
            + ", ".join(mismatch_names)
            + f" (active query model is `{active_embedding_model}`). "
            "Re-index in My Documents to align embeddings."
        )


def _get_rag_service(provided: RAGService | None) -> RAGService:
    """Return the injected `RAGService` or build one from current settings."""
    if provided is not None:
        return provided
    settings = get_settings()
    sqlite_manager = SQLiteManager(settings.sqlite_db_path)
    vector_store = VectorStoreManager(settings.chroma_db_path)
    embedding_service = EmbeddingService(model_name=settings.embedding_model)
    ai_service = AIService(settings)
    return RAGService(
        sqlite_manager,
        vector_store,
        embedding_service,
        ai_service,
        default_top_k=settings.rag_top_k,
    )


def render_ask_documents_page(
    status: WorkspaceStatus,
    rag_service: RAGService | None = None,
) -> None:
    """Render the Ask My Documents RAG Q&A view with source attribution."""
    render_page_intro(
        title="Ask My Documents",
        description=(
            "Ask questions grounded in your indexed ChromaDB document chunks, "
            "with separate source citations (filename, page, chunk) powered by Gemini."
        ),
    )

    if status.workspace_id is None:
        st.error("Active workspace is unavailable. Please restart the application.")
        return

    workspace_id = status.workspace_id
    service = _get_rag_service(rag_service)

    try:
        indexed_docs = service.list_indexed_documents(workspace_id)
        total_vectors = service.get_workspace_vector_count(workspace_id)
    except Exception as exc:
        st.error(f"Could not inspect indexed workspace knowledge: {exc}")
        return

    scope_options: list[tuple[str, int | None]] = [
        ("All indexed documents in workspace", None)
    ]
    for doc in indexed_docs:
        scope_options.append(
            (
                f"{doc.filename} ({doc.vector_chunk_count} chunk(s)) [{doc.document_uid}]",
                doc.id,
            )
        )

    cols = st.columns(3)
    with cols[0]:
        render_summary_card(
            label="Indexed Knowledge Base",
            value=f"{len(indexed_docs)} doc(s)",
            delta=f"{total_vectors} chunk(s) in ChromaDB",
            caption="Processed and embedded documents available for retrieval.",
        )
    with cols[1]:
        render_summary_card(
            label="Embedding Model",
            value=service.embedding_model,
            delta=f"Top-K default: {service.default_top_k}",
            caption="Query text is embedded with the exact same local model.",
        )
    with cols[2]:
        render_summary_card(
            label="Gemini Synthesis",
            value=service.ai_model_name,
            delta="API key configured" if service.is_ai_configured else "API key missing",
            caption="General AI Chat remains separate under the AI Chat page.",
        )

    if not service.is_ai_configured:
        st.warning(
            "Gemini API key is not configured. Copy `.env.example` to `.env`, "
            "add `GEMINI_API_KEY`, and restart Streamlit to generate grounded answers."
        )

    if total_vectors == 0:
        render_empty_state(
            title="No Indexed Vectors Available Yet",
            message=(
                "Go to My Documents to upload a PDF, click Process Document, and "
                "click Index Vectors before querying your knowledge base."
            ),
            next_step="My Documents -> Process Document -> Index Vectors",
        )

    with st.container(border=True):
        st.markdown("#### Ask a Document-Grounded Question")
        selected_label = st.selectbox(
            "Document Search Scope",
            options=[label for label, _ in scope_options],
            index=0,
            key="ask_docs_scope_select",
        )
        selected_doc_id = dict(scope_options).get(selected_label)
        top_k = st.slider(
            "Retrieved Chunks (Top-K)",
            min_value=1,
            max_value=MAX_RAG_TOP_K,
            value=service.default_top_k,
            key="ask_docs_top_k",
        )
        _render_scope_index_warnings(
            indexed_docs,
            selected_doc_id,
            service.embedding_model,
        )
        with st.form("ask_documents_form", clear_on_submit=False):
            question = st.text_input(
                "Question",
                max_chars=MAX_RAG_QUESTION_CHARS,
                placeholder="e.g., What database backend does the architecture use?",
                key="ask_docs_question_input",
            )
            submit_col, clear_col = st.columns([3, 1])
            with submit_col:
                submitted = st.form_submit_button(
                    "Ask My Documents",
                    type="primary",
                    use_container_width=True,
                )
            with clear_col:
                cleared = st.form_submit_button(
                    "Clear Answer",
                    use_container_width=True,
                )

    if cleared:
        st.session_state.pop(_RAG_RESULT_KEY, None)
        st.session_state.pop(_RAG_ERROR_KEY, None)
        st.rerun()

    if submitted:
        # Clear any prior answer and error before starting the new request so a
        # failure never leaves a stale RAG answer or stale sources displayed.
        st.session_state.pop(_RAG_RESULT_KEY, None)
        st.session_state.pop(_RAG_ERROR_KEY, None)
        try:
            with st.spinner("Retrieving relevant document chunks and asking Gemini..."):
                result = service.ask_question(
                    workspace_id=workspace_id,
                    question=question,
                    document_id=selected_doc_id,
                    top_k=int(top_k),
                )
            st.session_state[_RAG_RESULT_KEY] = result
        except (RAGError, AIServiceError, DatabaseError) as exc:
            st.session_state[_RAG_ERROR_KEY] = str(exc)

    last_error = st.session_state.get(_RAG_ERROR_KEY)
    if last_error:
        st.error(str(last_error))

    last_result = st.session_state.get(_RAG_RESULT_KEY)
    if isinstance(last_result, RAGResult):
        with st.container(border=True):
            st.markdown("#### Grounded Answer")
            st.caption(
                f"Scope: {last_result.scope_label} | Retrieved: "
                f"{last_result.retrieved_count} chunk(s) | Context: "
                f"{last_result.context_char_count:,} chars | Model: `{last_result.model}`"
            )
            if last_result.insufficient_context:
                st.warning(last_result.answer)
            else:
                st.markdown(last_result.answer)

        st.markdown(f"#### Retrieved Sources ({len(last_result.sources)})")
        if not last_result.sources:
            st.info("No source passages were retrieved for this query.")
        else:
            for src in last_result.sources:
                with st.expander(
                    f"[Source {src.source_number}] {src.filename} — Page {src.page_number}, "
                    f"Chunk #{src.chunk_index} (similarity: {src.similarity_score:.3f})"
                ):
                    st.caption(
                        f"Chunk ID: `{src.chunk_id}` | Doc ID: `{src.document_uid}` "
                        f"(record #{src.document_id}) | Page: {src.page_number} | "
                        f"Model: `{src.embedding_model}`"
                    )
                    st.text(src.text)
