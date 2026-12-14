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


def render_documents_page(
    status: WorkspaceStatus,
    document_service: DocumentService | None = None,
) -> None:
    """Render the My Documents upload, listing, and deletion workspace."""
    render_page_intro(
        title="My Documents",
        description=(
            "Upload and organize PDF and TXT documents in local workspace storage "
            "with SQLite metadata tracking."
        ),
    )

    flash_msg = st.session_state.pop(_DOCUMENTS_FLASH_KEY, None)
    if flash_msg:
        st.success(flash_msg)

    if status.workspace_id is None:
        st.error("Active workspace is unavailable. Please restart the application.")
        return

    workspace_id = status.workspace_id
    service = _get_document_service(document_service)

    try:
        documents = service.list_documents(workspace_id)
    except DatabaseError as exc:
        st.error(f"Could not load uploaded documents: {exc}")
        return

    total_bytes = sum(doc.file_size_bytes for doc in documents)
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
            label="Indexed Chunks",
            value="0",
            delta="RAG pending",
            caption="Text extraction and ChromaDB indexing arrive in later cycles.",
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
                    st.caption(f"Storage ref: `{doc.file_path}`")
                with action_col:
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
