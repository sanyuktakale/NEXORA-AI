"""Sidebar branding and session-state navigation helpers for NEXORA AI."""

from __future__ import annotations

from collections.abc import Callable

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
    "AI Chat": "Conversational AI assistant powered by Gemini.",
    "My Documents": "Personal document library and local uploads.",
    "Notes": "Personal knowledge notes workspace (SQLite).",
    "Ask My Documents": "Standalone semantic vector search & grounded Gemini RAG Q&A.",
    "Voice Assistant": "Gnani Prisma voice transcription, review, and AI/RAG Q&A.",
    "AI Tools": "Gemini productivity tools and controlled AI Agent with approved internal tool execution.",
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


def render_unauthenticated_sidebar(app_name: str, app_env: str) -> None:
    """Render minimal sidebar branding while blocking private navigation links."""
    with st.sidebar:
        st.title(app_name)
        st.caption("Your Personal AI Knowledge Workspace")
        st.caption(f"Cycle 14 | Environment: `{app_env}`")
        st.divider()
        st.info("Sign in or create an account to access workspace pages.")


def render_sidebar(
    app_name: str,
    app_env: str,
    *,
    username: str = "",
    display_name: str = "",
    on_logout: Callable[[], None] | None = None,
) -> str:
    """Render branded NEXORA sidebar navigation and return the selected page."""
    init_navigation_state()

    with st.sidebar:
        st.title(app_name)
        st.caption("Your Personal AI Knowledge Workspace")
        st.caption(f"Cycle 14 | Environment: `{app_env}`")
        if username:
            label = f"{display_name} (`@{username}`)" if display_name and display_name != username else f"`@{username}`"
            st.caption(f"Signed in as {label}")
        st.divider()

        selected_page = st.radio(
            "Workspace Navigation",
            options=PAGES,
            key=NAV_STATE_KEY,
        )

        if username and on_logout is not None:
            st.divider()
            st.button(
                "Log Out",
                key="sidebar_logout_btn",
                on_click=on_logout,
                use_container_width=True,
            )

        st.divider()
        st.caption(PAGE_DESCRIPTIONS.get(selected_page, ""))
        st.caption(
            "OCR for scanned PDFs remains scheduled for upcoming cycles."
        )

    return str(selected_page)
