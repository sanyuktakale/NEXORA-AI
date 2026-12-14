"""Home dashboard view for NEXORA AI (Cycle 3)."""

from __future__ import annotations

import streamlit as st

from components.layout import (
    render_architecture_overview,
    render_environment_status,
    render_overview,
    render_summary_card,
)
from components.navigation import (
    PAGE_VISITS_COUNT_KEY,
    PAGES,
    VISITED_PAGES_KEY,
    navigate_to,
)
from services.workspace_service import WorkspaceStatus


def render_home_page(status: WorkspaceStatus) -> None:
    """Render the NEXORA AI home dashboard with welcome, summary cards, and quick links."""
    with st.container(border=True):
        st.markdown("### Welcome to NEXORA AI")
        st.write(
            "Organize your documents, capture personal notes, and prepare your "
            "knowledge workspace. This Cycle 3 release establishes the dashboard "
            "and navigation structure; AI, SQLite, and RAG backends will be "
            "connected in upcoming cycles."
        )
        quick_cols = st.columns(4)
        quick_targets = (
            ("Open AI Chat", "AI Chat"),
            ("My Documents", "My Documents"),
            ("Open Notes", "Notes"),
            ("Ask My Documents", "Ask My Documents"),
        )
        for col, (label, target) in zip(quick_cols, quick_targets):
            with col:
                st.button(
                    label,
                    key=f"home_quick_{target}",
                    on_click=navigate_to,
                    args=(target,),
                    use_container_width=True,
                )

    st.markdown("### Workspace Summary")
    visits_count = int(st.session_state.get(PAGE_VISITS_COUNT_KEY, 0))
    visited_pages = st.session_state.get(VISITED_PAGES_KEY, [])
    explored_count = len(visited_pages) if isinstance(visited_pages, list) else 0

    summary_cols = st.columns(3)
    with summary_cols[0]:
        render_summary_card(
            label="Documents",
            value="0",
            delta="Placeholder (SQLite pending)",
            caption="Document ingestion and vector indexing are not enabled yet.",
        )
    with summary_cols[1]:
        render_summary_card(
            label="Notes",
            value="0",
            delta="Placeholder (Storage pending)",
            caption="Personal note persistence will be connected in a future cycle.",
        )
    with summary_cols[2]:
        render_summary_card(
            label="Workspace Activity",
            value=f"{visits_count} views",
            delta=f"{explored_count}/{len(PAGES)} sections visited",
            caption="Reflects live navigation activity in this session only.",
        )

    st.markdown("### Workspace Sections")
    module_cards = (
        (
            "AI Chat",
            "Conversational assistant for brainstorming and Q&A.",
            "Planned: Gemini (`services/ai_service.py`)",
        ),
        (
            "My Documents",
            "Upload, organize, and track personal knowledge files.",
            "Planned: SQLite + ChromaDB (`database/`)",
        ),
        (
            "Notes",
            "Create and review personal study and project notes.",
            "Planned: SQLite (`database/sqlite_manager.py`)",
        ),
        (
            "Ask My Documents",
            "Ask questions grounded in your uploaded knowledge base.",
            "Planned: RAG (`services/knowledge_service.py`)",
        ),
        (
            "Voice Assistant",
            "Speech-to-text and voice interaction workspace.",
            "Planned: Gnani (`services/speech_service.py`)",
        ),
        (
            "AI Tools",
            "Focused utilities like summarizers and study helpers.",
            "Planned: Modular AI services",
        ),
    )

    for row_start in range(0, len(module_cards), 3):
        cols = st.columns(3)
        for col, (title, desc, planned) in zip(cols, module_cards[row_start : row_start + 3]):
            with col:
                with st.container(border=True):
                    st.markdown(f"#### {title}")
                    st.write(desc)
                    st.caption(planned)
                    st.button(
                        f"Go to {title}",
                        key=f"home_card_{title}",
                        on_click=navigate_to,
                        args=(title,),
                        use_container_width=True,
                    )

    with st.expander("Workspace Architecture & Environment Diagnostics (Cycle 1–2)"):
        render_overview()
        st.divider()
        render_architecture_overview()
        st.divider()
        render_environment_status(status)
