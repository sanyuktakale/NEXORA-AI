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
from services.document_service import (
    MAX_DOCUMENT_SIZE_BYTES,
    DocumentService,
    DocumentValidationError,
    format_file_size,
)
from services.pdf_service import PDFProcessingError, PDFProcessingService
from services.workspace_service import WorkspaceStatus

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
    sqlite_manager = getattr(document_service, "_sqlite_manager", None)
    if sqlite_manager is None:
        settings = get_settings()
        sqlite_manager = SQLiteManager(settings.sqlite_db_path)
    return PDFProcessingService(sqlite_manager, document_service)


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
) -> None:
    """Render the My Documents upload, PDF text extraction, listing, and deletion workspace."""
    render_page_intro(
        title="My Documents",
        description=(
            "Upload and organize PDF and TXT documents in local workspace storage, "
            "and extract searchable page text from uploaded PDFs."
        ),
    )

    flash_msg = st.session_state.pop(_DOCUMENTS_FLASH_KEY, None)
    if flash_msg:
        _render_flash_banner(flash_msg)

    if status.workspace_id is None:
        st.error("Active workspace is unavailable. Please restart the application.")
        return

    workspace_id = status.workspace_id
    service = _get_document_service(document_service)
    active_pdf_service = _get_pdf_service(pdf_service, service)

    try:
        documents = service.list_documents(workspace_id)
        total_extracted_pages = active_pdf_service.get_total_extracted_pages(
            workspace_id
        )
    except DatabaseError as exc:
        st.error(f"Could not load uploaded documents: {exc}")
        return

    total_bytes = sum(doc.file_size_bytes for doc in documents)
    processed_pdf_count = sum(1 for doc in documents if doc.status == "processed")
    cols = st.columns(3)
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
            caption="Page-by-page PDF text stored in SQLite; RAG arrives later.",
        )
    with cols[2]:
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
                        f"Uploaded: `{doc.created_at}` | Status: `{doc.status}`"
                    )
                    if doc.status == "processed":
                        st.caption(
                            f"Pages: {doc.page_count} | Extracted chars: {doc.extracted_char_count:,} | "
                            f"Processed: `{doc.processed_at}`"
                        )
                    elif doc.processed_at:
                        st.caption(f"Last processed attempt: `{doc.processed_at}`")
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
                                    workspace_id, doc.id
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
                                service.delete_document(workspace_id, doc.id)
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
                            workspace_id, doc.id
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
