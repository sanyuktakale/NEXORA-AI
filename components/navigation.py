"""Sidebar branding and session-state navigation helpers for NEXORA AI."""

from __future__ import annotations

import streamlit as st

PAGES: tuple[str, ...] = (
    "Home",
    "AI Chat",
    "My Documents",
    "Notes",
    "Ask My Documents",
    "Voice Assistant",
    "AI Tools",
)

PAGE_DESCRIPTIONS: dict[str, str] = {
    "Home": "Workspace summary, quick actions, and system diagnostics.",
    "AI Chat": "Conversational AI assistant (Gemini placeholder).",
    "My Documents": "Personal document library and indexing status.",
    "Notes": "Personal knowledge notes workspace (SQLite placeholder).",
    "Ask My Documents": "Semantic Q&A over uploaded documents (RAG placeholder).",
    "Voice Assistant": "Voice input and transcription (Gnani placeholder).",
    "AI Tools": "Structured AI utilities and environment readiness.",
}

NAV_STATE_KEY = "nexora_active_page"
VISITED_PAGES_KEY = "nexora_visited_pages"
PAGE_VISITS_COUNT_KEY = "nexora_page_visits_count"


def init_navigation_state() -> str:
    """Initialize and validate navigation state in `st.session_state`."""
    current_page = st.session_state.get(NAV_STATE_KEY)
    if current_page not in PAGES:
        st.session_state[NAV_STATE_KEY] = PAGES[0]

    if VISITED_PAGES_KEY not in st.session_state or not isinstance(
        st.session_state[VISITED_PAGES_KEY], list
    ):
        st.session_state[VISITED_PAGES_KEY] = []

    if PAGE_VISITS_COUNT_KEY not in st.session_state or not isinstance(
        st.session_state[PAGE_VISITS_COUNT_KEY], int
    ):
        st.session_state[PAGE_VISITS_COUNT_KEY] = 0

    return str(st.session_state[NAV_STATE_KEY])


def navigate_to(page_name: str) -> None:
    """Safely update the active workspace page in `st.session_state`."""
    if page_name in PAGES:
        st.session_state[NAV_STATE_KEY] = page_name
    else:
        st.session_state[NAV_STATE_KEY] = PAGES[0]


def record_page_visit(page_name: str) -> None:
    """Track genuine page visits in the current Streamlit session."""
    init_navigation_state()
    if page_name in PAGES:
        visited: list[str] = st.session_state[VISITED_PAGES_KEY]
        if page_name not in visited:
            visited.append(page_name)
        st.session_state[PAGE_VISITS_COUNT_KEY] += 1


def render_sidebar(app_name: str, app_env: str) -> str:
    """Render branded NEXORA sidebar navigation and return the selected page."""
    init_navigation_state()

    with st.sidebar:
        st.title(app_name)
        st.caption("Your Personal AI Knowledge Workspace")
        st.caption(f"Cycle 3 UI | Environment: `{app_env}`")
        st.divider()

        selected_page = st.radio(
            "Workspace Navigation",
            options=PAGES,
            key=NAV_STATE_KEY,
        )

        st.divider()
        st.caption(PAGE_DESCRIPTIONS.get(selected_page, ""))
        st.caption(
            "AI, SQLite, ChromaDB, RAG, and Gnani integrations are "
            "scheduled for upcoming cycles."
        )

    return str(selected_page)
