"""Ask My Documents (RAG) workspace view for NEXORA AI (Cycle 9)."""

from __future__ import annotations

import streamlit as st

from components.layout import (
    render_empty_state,
    render_page_intro,
    render_summary_card,
)
from components.pages.semantic_search import (
    render_semantic_search_panel,
    render_source_document_actions,
)
from config.settings import get_settings
from database.sqlite_manager import DatabaseError, SQLiteManager
from database.vector_store import VectorStoreManager
from services.ai_service import AIService, AIServiceError
from services.document_service import DocumentService
from services.embedding_service import EmbeddingService
from services.rag_service import (
    MAX_RAG_QUESTION_CHARS,
    MAX_RAG_TOP_K,
    RAGError,
    RAGResult,
    RAGService,
)
from services.semantic_search_service import (
    RELEVANCE_SCORE_EXPLANATION,
    SemanticSearchService,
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


def _get_document_service(provided: DocumentService | None) -> DocumentService:
    """Return the injected `DocumentService` or construct one from settings."""
    if provided is not None:
        return provided
    settings = get_settings()
    return DocumentService(
        SQLiteManager(settings.sqlite_db_path),
        settings.data_dir / "documents",
        vector_store=VectorStoreManager(settings.chroma_db_path),
    )


def _get_search_service(provided: SemanticSearchService | None) -> SemanticSearchService:
    """Return the injected `SemanticSearchService` or build one from current settings."""
    if provided is not None:
        return provided
    settings = get_settings()
    return SemanticSearchService(
        SQLiteManager(settings.sqlite_db_path),
        VectorStoreManager(settings.chroma_db_path),
        EmbeddingService(model_name=settings.embedding_model),
        default_top_k=settings.search_top_k,
    )


def render_ask_documents_page(
    status: WorkspaceStatus,
    rag_service: RAGService | None = None,
    search_service: SemanticSearchService | None = None,
    document_service: DocumentService | None = None,
) -> None:
    """Render Semantic Search and RAG Document Q&A workspace tabs cleanly separated."""
    render_page_intro(
        title="Ask My Documents",
        description=(
            "Search your indexed ChromaDB document passages semantically without calling an LLM, "
            "or ask document-grounded questions powered by Gemini with verified source citations."
        ),
    )

    if status.workspace_id is None or status.user_id is None:
        st.error("Authentication required. Please sign in to access Ask My Documents.")
        return

    workspace_id = status.workspace_id
    user_id = status.user_id
    doc_service = _get_document_service(document_service)
    active_search_service = _get_search_service(search_service)
    service = _get_rag_service(rag_service)

    search_tab, rag_tab = st.tabs(
        ["Semantic Search", "Ask My Documents (RAG Q&A)"]
    )
    with search_tab:
        render_semantic_search_panel(
            status,
            search_service=active_search_service,
            document_service=doc_service,
        )

    with rag_tab:
        _render_rag_qa_section(workspace_id, user_id, service, doc_service)


def _render_rag_qa_section(
    workspace_id: int,
    user_id: int,
    service: RAGService,
    doc_service: DocumentService,
) -> None:
    """Render the Gemini-powered grounded RAG Q&A workflow with verified citations."""

    try:
        indexed_docs = service.list_indexed_documents(workspace_id, user_id=user_id)
        total_vectors = service.get_workspace_vector_count(workspace_id, user_id=user_id)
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
                    user_id=user_id,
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
            if last_result.citation_warning:
                st.warning(last_result.citation_warning)
            if last_result.insufficient_context:
                st.warning(last_result.answer)
            else:
                st.markdown(last_result.answer)

        st.markdown(f"#### Retrieved Sources & Verified Citations ({len(last_result.sources)})")
        if not last_result.sources:
            st.info("No source passages were retrieved for this query.")
        else:
            st.caption(RELEVANCE_SCORE_EXPLANATION)
            for src in last_result.sources:
                cited_tag = " [Cited in Answer]" if src.cited_in_answer else " [Retrieved Context]"
                header = (
                    f"{src.citation_label or f'[Source {src.source_number}] {src.filename} — Page {src.page_number}, Chunk #{src.chunk_index}'}"
                    f"{cited_tag} (cosine similarity: {src.similarity_score:.3f})"
                )
                with st.expander(header):
                    st.caption(
                        f"Chunk ID: `{src.chunk_id}` | Doc ID: `{src.document_uid}` "
                        f"(record #{src.document_id}) | Page: {src.page_number} | "
                        f"Model: `{src.embedding_model}` | Verified chunk: `{src.verified_chunk}`"
                    )
                    st.write(src.snippet)
                    st.text(src.text)
                    render_source_document_actions(
                        doc_service,
                        workspace_id=workspace_id,
                        user_id=user_id,
                        document_id=src.document_id,
                        document_uid=src.document_uid,
                        filename=src.filename,
                        page_number=src.page_number,
                        key_prefix=f"rag_src_{src.source_number}_{src.chunk_id}",
                    )
