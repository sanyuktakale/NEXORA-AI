"""My Documents management view for NEXORA AI (Cycle 5)."""

from __future__ import annotations

import streamlit as st

from components.layout import (
    render_empty_state,
    render_page_intro,
    render_summary_card,
)
from config.settings import get_settings
from database.sqlite_manager import DatabaseError, SQLiteManager
from database.vector_store import VectorStoreError, VectorStoreManager
from services.chunking_service import TextChunker
from services.document_service import (
    MAX_DOCUMENT_SIZE_BYTES,
    DocumentService,
    DocumentValidationError,
    format_file_size,
)
from services.embedding_service import EmbeddingService
from services.indexing_service import IndexingError, VectorIndexingService
from services.pdf_service import PDFProcessingError, PDFProcessingService
from services.workspace_service import WorkspaceStatus
from utils.helpers import get_logger

LOGGER = get_logger("nexora.components.pages.documents")

_CONFIRM_DELETE_DOC_KEY = "nexora_confirm_delete_doc_id"
_DOCUMENTS_FLASH_KEY = "nexora_documents_flash"


def _get_document_service(provided: DocumentService | None) -> DocumentService:
    if provided is not None:
        return provided
    settings = get_settings()
    return DocumentService(
        SQLiteManager(settings.sqlite_db_path),
        settings.data_dir / "documents",
    )


def _get_pdf_service(
    provided: PDFProcessingService | None,
    document_service: DocumentService,
) -> PDFProcessingService:
    if provided is not None:
        return provided
    sqlite_manager = getattr(document_service, "sqlite_manager", None) or getattr(
        document_service, "_sqlite_manager", None
    )
    if sqlite_manager is None:
        settings = get_settings()
        sqlite_manager = SQLiteManager(settings.sqlite_db_path)
    return PDFProcessingService(sqlite_manager, document_service)


def _get_indexing_service(
    provided: VectorIndexingService | None,
    document_service: DocumentService,
) -> VectorIndexingService:
    if provided is not None:
        return provided
    settings = get_settings()
    sqlite_manager = getattr(document_service, "sqlite_manager", None) or SQLiteManager(
        settings.sqlite_db_path
    )
    vector_store = getattr(document_service, "vector_store", None) or VectorStoreManager(
        settings.chroma_db_path
    )
    chunker = TextChunker(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    embedding_service = EmbeddingService(model_name=settings.embedding_model)
    return VectorIndexingService(
        sqlite_manager,
        vector_store,
        chunker,
        embedding_service,
    )


def _render_flash_banner(flash_payload: object) -> None:
    if isinstance(flash_payload, tuple) and len(flash_payload) == 2:
        level, message = flash_payload
        if level == "error":
            st.error(message)
        elif level == "warning":
            st.warning(message)
        elif level == "info":
            st.info(message)
        else:
            st.success(message)
    elif isinstance(flash_payload, str) and flash_payload:
        st.success(flash_payload)


def render_documents_page(
    status: WorkspaceStatus,
    document_service: DocumentService | None = None,
    pdf_service: PDFProcessingService | None = None,
    indexing_service: VectorIndexingService | None = None,
) -> None:
    """Render the My Documents upload, PDF text extraction, vector indexing, and deletion workspace."""
    render_page_intro(
        title="My Documents",
        description=(
            "Upload and organize PDF and TXT documents in local workspace storage, "
            "extract page text from PDFs, and build local ChromaDB vector embeddings."
        ),
    )

    flash_msg = st.session_state.pop(_DOCUMENTS_FLASH_KEY, None)
    if flash_msg:
        _render_flash_banner(flash_msg)

    if status.workspace_id is None or status.user_id is None:
        st.error("Authentication required. Please sign in to access My Documents.")
        return

    workspace_id = status.workspace_id
    user_id = status.user_id
    service = _get_document_service(document_service)
    active_pdf_service = _get_pdf_service(pdf_service, service)
    active_indexing_service = _get_indexing_service(indexing_service, service)

    try:
        documents = service.list_documents(workspace_id, user_id=user_id)
        total_extracted_pages = active_pdf_service.get_total_extracted_pages(
            workspace_id, user_id=user_id
        )
        total_indexed_chunks = active_indexing_service.get_total_indexed_chunks(
            workspace_id, user_id=user_id
        )
    except DatabaseError as exc:
        st.error(f"Could not load uploaded documents: {exc}")
        return

    total_bytes = sum(doc.file_size_bytes for doc in documents)
    processed_pdf_count = sum(1 for doc in documents if doc.status == "processed")
    indexed_doc_count = sum(1 for doc in documents if doc.vector_status == "indexed")
    cols = st.columns(4)
    with cols[0]:
        render_summary_card(
            label="Uploaded Files",
            value=str(len(documents)),
            delta=format_file_size(total_bytes),
            caption="Stored safely under local `data/documents/`.",
        )
    with cols[1]:
        render_summary_card(
            label="Processed PDFs",
            value=str(processed_pdf_count),
            delta=f"{total_extracted_pages} page(s) extracted",
            caption="Page-by-page PDF text stored in SQLite.",
        )
    with cols[2]:
        render_summary_card(
            label="Vector Index (ChromaDB)",
            value=f"{indexed_doc_count} docs",
            delta=f"{total_indexed_chunks} chunk(s) stored",
            caption=(
                f"Model: `{active_indexing_service.embedding_service.model_name}` "
                "(semantic Q&A arrives in Cycle 10)."
            ),
        )
    with cols[3]:
        render_summary_card(
            label="Storage Status",
            value="Connected",
            delta=str(status.sqlite_status.get("backend", "SQLite")),
            caption=f"Workspace #{workspace_id} | Max upload: {format_file_size(MAX_DOCUMENT_SIZE_BYTES)}",
        )

    with st.container(border=True):
        st.markdown("#### Upload Document (PDF or TXT)")
        st.caption(
            f"Supported formats: `.pdf`, `.txt` | Maximum file size: "
            f"{format_file_size(MAX_DOCUMENT_SIZE_BYTES)}. "
            "Duplicate filenames are preserved with unique IDs."
        )
        with st.form("upload_document_form", clear_on_submit=True):
            uploaded_file = st.file_uploader(
                "Choose a PDF or TXT file",
                type=["pdf", "txt"],
                accept_multiple_files=False,
            )
            upload_submitted = st.form_submit_button(
                "Upload Document",
                use_container_width=True,
            )

        if upload_submitted:
            if uploaded_file is None:
                st.warning("Please select a `.pdf` or `.txt` file to upload.")
            else:
                try:
                    record = service.upload_document(
                        workspace_id=workspace_id,
                        raw_filename=uploaded_file.name,
                        content=uploaded_file.getvalue(),
                        user_id=user_id,
                    )
                    st.session_state.pop(_CONFIRM_DELETE_DOC_KEY, None)
                    st.session_state[_DOCUMENTS_FLASH_KEY] = (
                        f"Uploaded '{record.filename}' (`{record.document_uid}`)."
                    )
                    st.rerun()
                except (DocumentValidationError, DatabaseError, OSError) as exc:
                    st.error(str(exc))

    st.markdown(f"#### Uploaded Documents ({len(documents)})")
    if not documents:
        render_empty_state(
            title="No Documents Uploaded Yet",
            message=(
                "Upload a PDF or TXT document above to store it in your local "
                "workspace and track its metadata in SQLite."
            ),
            next_step="Text extraction & ChromaDB indexing in upcoming cycles",
        )
    else:
        for doc in documents:
            with st.container(border=True):
                info_col, action_col = st.columns([3, 1.2])
                with info_col:
                    st.markdown(f"**{doc.filename}** (`{doc.file_type.upper()}`)")
                    st.caption(
                        f"ID: `{doc.document_uid}` | Size: {format_file_size(doc.file_size_bytes)} | "
                        f"Uploaded: `{doc.created_at}` | PDF Status: `{doc.status}` | "
                        f"Vector Index: `{doc.vector_status}`"
                    )
                    if doc.status == "processed":
                        st.caption(
                            f"Pages: {doc.page_count} | Extracted chars: {doc.extracted_char_count:,} | "
                            f"Processed: `{doc.processed_at}`"
                        )
                    elif doc.processed_at:
                        st.caption(f"Last processed attempt: `{doc.processed_at}`")
                    if doc.vector_status == "indexed":
                        st.caption(
                            f"Indexed chunks: {doc.vector_chunk_count} | Model: `{doc.embedding_model}` | "
                            f"Indexed: `{doc.indexed_at}`"
                        )
                    elif doc.vector_status == "stale":
                        st.warning(
                            "Extracted text changed since this document was indexed. "
                            "Click 'Re-index Vectors' to refresh ChromaDB."
                        )
                    elif doc.vector_status == "failed" and doc.indexing_error:
                        st.error(f"Vector indexing failed: {doc.indexing_error}")
                    st.caption(f"Storage ref: `{doc.file_path}`")
                    if doc.status == "no_text" and doc.processing_error:
                        st.warning(doc.processing_error)
                    elif doc.status == "failed" and doc.processing_error:
                        st.error(doc.processing_error)
                with action_col:
                    if (
                        doc.file_type.lower() == "pdf"
                        and st.session_state.get(_CONFIRM_DELETE_DOC_KEY) != doc.id
                    ):
                        if st.button(
                            "Process Document",
                            key=f"process_doc_{doc.id}",
                            type="primary",
                            use_container_width=True,
                        ):
                            try:
                                result = active_pdf_service.process_document(
                                    workspace_id, doc.id, user_id=user_id
                                )
                                flash_level = "success"
                                if result.status == "failed":
                                    flash_level = "error"
                                elif result.status == "no_text":
                                    flash_level = "warning"
                                elif result.skipped:
                                    flash_level = "info"
                                st.session_state[_DOCUMENTS_FLASH_KEY] = (
                                    flash_level,
                                    f"'{doc.filename}': {result.message}",
                                )
                            except (PDFProcessingError, DatabaseError) as exc:
                                st.session_state[_DOCUMENTS_FLASH_KEY] = (
                                    "error",
                                    f"'{doc.filename}': {exc}",
                                )
                            st.rerun()
                    if (
                        doc.status == "processed"
                        and st.session_state.get(_CONFIRM_DELETE_DOC_KEY) != doc.id
                    ):
                        index_label = (
                            "Re-index Vectors"
                            if doc.vector_status in {"indexed", "stale", "failed"}
                            else "Index Vectors"
                        )
                        if st.button(
                            index_label,
                            key=f"index_vectors_{doc.id}",
                            use_container_width=True,
                        ):
                            try:
                                idx_result = active_indexing_service.index_document(
                                    workspace_id,
                                    doc.id,
                                    user_id=user_id,
                                    force=(doc.vector_status == "indexed"),
                                )
                                idx_level = "success"
                                if idx_result.status == "failed":
                                    idx_level = "error"
                                elif idx_result.skipped:
                                    idx_level = "info"
                                st.session_state[_DOCUMENTS_FLASH_KEY] = (
                                    idx_level,
                                    f"'{doc.filename}': {idx_result.message}",
                                )
                            except (IndexingError, DatabaseError) as exc:
                                st.session_state[_DOCUMENTS_FLASH_KEY] = (
                                    "error",
                                    f"'{doc.filename}': {exc}",
                                )
                            st.rerun()
                    if (
                        (doc.vector_chunk_count > 0 or doc.vector_status == "indexed")
                        and st.session_state.get(_CONFIRM_DELETE_DOC_KEY) != doc.id
                    ):
                        if st.button(
                            "Delete Vectors",
                            key=f"delete_vectors_{doc.id}",
                            use_container_width=True,
                        ):
                            try:
                                removed_vectors = (
                                    active_indexing_service.delete_document_vectors(
                                        workspace_id, doc.id, user_id=user_id
                                    )
                                )
                                st.session_state[_DOCUMENTS_FLASH_KEY] = (
                                    "info",
                                    f"'{doc.filename}': deleted {removed_vectors} stored vector(s) from ChromaDB.",
                                )
                            except (VectorStoreError, DatabaseError) as exc:
                                st.session_state[_DOCUMENTS_FLASH_KEY] = (
                                    "error",
                                    f"'{doc.filename}': {exc}",
                                )
                            st.rerun()
                    if st.session_state.get(_CONFIRM_DELETE_DOC_KEY) != doc.id:
                        if st.button(
                            "Remove",
                            key=f"request_delete_doc_{doc.id}",
                            use_container_width=True,
                        ):
                            st.session_state[_CONFIRM_DELETE_DOC_KEY] = doc.id
                            st.rerun()
                    else:
                        st.warning(f"Remove '{doc.filename}'?")
                        if st.button(
                            "Confirm Remove",
                            key=f"confirm_delete_doc_{doc.id}",
                            type="primary",
                            use_container_width=True,
                        ):
                            try:
                                removed_name = doc.filename
                                try:
                                    active_indexing_service.delete_document_vectors(
                                        workspace_id, doc.id, user_id=user_id
                                    )
                                except VectorStoreError as exc:
                                    LOGGER.warning(
                                        "Vector cleanup failed for '%s': %s",
                                        doc.document_uid,
                                        exc,
                                    )
                                service.delete_document(
                                    workspace_id, doc.id, user_id=user_id
                                )
                                st.session_state.pop(_CONFIRM_DELETE_DOC_KEY, None)
                                st.session_state[_DOCUMENTS_FLASH_KEY] = (
                                    f"Removed document '{removed_name}'."
                                )
                                st.rerun()
                            except (DocumentValidationError, DatabaseError) as exc:
                                st.error(str(exc))
                        if st.button(
                            "Cancel",
                            key=f"cancel_delete_doc_{doc.id}",
                            use_container_width=True,
                        ):
                            st.session_state.pop(_CONFIRM_DELETE_DOC_KEY, None)
                            st.rerun()
                if doc.status == "processed":
                    try:
                        extracted_pages = active_pdf_service.get_extracted_pages(
                            workspace_id, doc.id, user_id=user_id
                        )
                    except DatabaseError as exc:
                        st.error(f"Could not load extracted text: {exc}")
                        extracted_pages = []
                    with st.expander(
                        f"View Extracted Text ({len(extracted_pages)} page(s) with text, {doc.extracted_char_count:,} chars)"
                    ):
                        if not extracted_pages:
                            st.info("No extracted page text is stored for this document.")
                        else:
                            for page in extracted_pages:
                                st.markdown(
                                    f"**Page {page.page_number}** ({page.char_count:,} chars)"
                                )
                                st.text(page.text_content)
                if doc.vector_status in {"indexed", "stale"} and doc.vector_chunk_count > 0:
                    try:
                        stored_vectors = active_indexing_service.list_document_vectors(
                            workspace_id,
                            doc.id,
                            user_id=user_id,
                            include_embeddings=False,
                        )
                    except (IndexingError, VectorStoreError, DatabaseError) as exc:
                        st.error(f"Could not inspect ChromaDB chunks: {exc}")
                        stored_vectors = []
                    with st.expander(
                        f"View Indexed Chunks ({len(stored_vectors)} vector(s) in ChromaDB)"
                    ):
                        if not stored_vectors:
                            st.info("No vectors currently found in ChromaDB for this document.")
                        else:
                            for vec in stored_vectors:
                                st.caption(
                                    f"Chunk `{vec.chunk_id}` | Page {vec.page_number} | "
                                    f"Chunk #{vec.chunk_index} | {vec.char_count:,} chars | "
                                    f"{vec.embedding_dimension}D ({vec.embedding_model})"
                                )
                                st.text(vec.text)
