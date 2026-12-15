"""Home dashboard view for NEXORA AI (Cycle 3–4)."""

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
            "Organize your documents, capture personal notes, chat with Gemini, "
            "run standalone semantic search, ask document-grounded RAG questions, "
            "transcribe voice prompts with Gnani Prisma, and run 6 Gemini "
            "productivity tools or a controlled AI Agent inside your private, "
            "user-isolated NEXORA workspace. Authenticated sessions, scrypt "
            "password hashing, SQLite/ChromaDB user isolation, Notes CRUD, PDF/TXT "
            "uploads, PDF extraction, Semantic Search, RAG Q&A with verified "
            "citations, Gnani STT Voice Assistant, AI Productivity Tools, and the "
            "Controlled AI Agent are active; OCR for scanned PDFs remains scheduled "
            "for upcoming cycles."
        )
        workspace_id_label = (
            str(status.workspace_id) if status.workspace_id is not None else "Pending"
        )
        user_label = (
            f" | User: `@{status.username}` (#{status.user_id})"
            if status.username
            else ""
        )
        st.caption(
            f"Active Workspace: **{status.workspace_name}** | "
            f"ID: `{workspace_id_label}`{user_label} | "
            f"Created: `{status.workspace_created_at}`"
        )
        if status.legacy_unclaimed_count > 0:
            st.caption(
                f"Quarantined pre-auth legacy records (`user_id IS NULL`): "
                f"{status.legacy_unclaimed_count} (hidden from private user workspaces)."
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
            value=str(status.document_count),
            delta="Upload + Extraction + ChromaDB active",
            caption="Upload PDFs/TXTs, extract text, and index vectors in My Documents.",
        )
    with summary_cols[1]:
        render_summary_card(
            label="Notes",
            value=str(status.note_count),
            delta="SQLite CRUD active",
            caption="Create, edit, and organize personal notes in the Notes page.",
        )
    with summary_cols[2]:
        render_summary_card(
            label="Workspace Activity",
            value=f"{visits_count} views",
            delta=f"{explored_count}/{len(PAGES)} sections visited",
            caption=(
                f"Workspace #{workspace_id_label} | "
                f"{status.sqlite_status.get('status', 'SQLite')}"
            ),
        )

    st.markdown("### Workspace Sections")
    module_cards = (
        (
            "AI Chat",
            "Conversational assistant for explanations, brainstorming, and Q&A.",
            "Active: Gemini (`services/ai_service.py`)",
        ),
        (
            "My Documents",
            "Upload, process, extract text, and index personal knowledge files.",
            "Active: Local upload + SQLite + PyPDF + ChromaDB",
        ),
        (
            "Notes",
            "Create and review personal study and project notes.",
            "Active: SQLite CRUD (`services/notes_service.py`)",
        ),
        (
            "Ask My Documents",
            "Run semantic similarity search and ask grounded RAG questions with citations.",
            "Active: Semantic Search + RAG (`services/semantic_search_service.py`, `services/rag_service.py`)",
        ),
        (
            "Voice Assistant",
            "Speech-to-text transcription with editable review and AI/RAG dispatch.",
            "Active: Gnani Prisma (`services/speech_service.py`)",
        ),
        (
            "AI Tools",
            "6 Gemini productivity tools plus a controlled AI Agent over approved internal tools.",
            "Active: Tools & Agent (`services/ai_tools_service.py`, `services/agent_service.py`)",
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
