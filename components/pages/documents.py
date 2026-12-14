"""My Documents placeholder view for NEXORA AI (Cycle 3)."""

from __future__ import annotations

import streamlit as st

from components.layout import (
    render_empty_state,
    render_page_intro,
    render_summary_card,
)
from services.workspace_service import WorkspaceStatus


def render_documents_page(status: WorkspaceStatus) -> None:
    """Render the My Documents library placeholder view."""
    render_page_intro(
        title="My Documents",
        description=(
            "Manage uploaded PDFs, text files, and Markdown documents for your "
            "personal knowledge base."
        ),
        placeholder_note=(
            "Placeholder UI (Cycle 3): Document parsing, SQLite metadata storage, "
            "and ChromaDB indexing will be implemented in future cycles."
        ),
    )

    cols = st.columns(3)
    with cols[0]:
        render_summary_card(
            label="Uploaded Files",
            value=str(status.document_count),
            delta="SQLite metadata ready",
            caption="Document upload workflow will be connected in an upcoming cycle.",
        )
    with cols[1]:
        render_summary_card(
            label="Indexed Chunks",
            value="0",
            delta="Vector index empty",
            caption="Awaiting ChromaDB vector store integration.",
        )
    with cols[2]:
        render_summary_card(
            label="Storage Status",
            value="Connected" if status.workspace_id is not None else "Planned",
            delta=str(status.sqlite_status.get("backend", "SQLite")),
            caption=f"Workspace #{status.workspace_id or '-'} | Data dir: {status.data_dir}",
        )

    render_empty_state(
        title="No Documents Uploaded Yet",
        message=(
            "Once document processing is added, your uploaded files, page counts, "
            "and indexing status will be listed here."
        ),
        next_step="SQLite & ChromaDB (`database/sqlite_manager.py`, `database/vector_store.py`)",
    )

    with st.container(border=True):
        st.markdown("#### Document Upload (Preview)")
        st.file_uploader(
            "Select documents to add to NEXORA AI (disabled in Cycle 3)",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
            disabled=True,
        )
