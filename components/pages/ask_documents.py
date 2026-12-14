"""Ask My Documents (RAG) placeholder view for NEXORA AI (Cycle 3)."""

from __future__ import annotations

import streamlit as st

from components.layout import (
    render_empty_state,
    render_page_intro,
    render_summary_card,
)
from services.workspace_service import WorkspaceStatus


def render_ask_documents_page(status: WorkspaceStatus) -> None:
    """Render the Ask My Documents RAG placeholder view."""
    render_page_intro(
        title="Ask My Documents",
        description=(
            "Query your personal document collection and inspect grounded answers "
            "with source references."
        ),
        placeholder_note=(
            "Placeholder UI (Cycle 3): Retrieval-Augmented Generation (RAG) and "
            "ChromaDB search are not implemented yet."
        ),
    )

    cols = st.columns(2)
    with cols[0]:
        render_summary_card(
            label="Indexed Knowledge Base",
            value="0 chunks",
            delta="Empty",
            caption="Upload and index documents in a later cycle to query them here.",
        )
    with cols[1]:
        render_summary_card(
            label="Vector Store Boundary",
            value=str(status.vector_store_status.get("backend", "ChromaDB")),
            delta="Placeholder",
            caption=str(status.vector_store_status.get("status", "Planned")),
        )

    with st.container(border=True):
        st.markdown("#### Ask a Question (Preview)")
        st.text_input(
            "Question",
            placeholder="e.g., What are the main points in my study notes?",
            disabled=True,
        )
        st.button(
            "Search Knowledge Base (Coming Soon)",
            disabled=True,
        )

    render_empty_state(
        title="No Grounded Answers Yet",
        message=(
            "When `services/knowledge_service.py` and ChromaDB retrieval are "
            "implemented, matching document passages and citations will appear here."
        ),
        next_step="RAG Pipeline (`services/knowledge_service.py`, `database/vector_store.py`)",
    )
