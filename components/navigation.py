"""Sidebar navigation component for NEXORA AI."""

from __future__ import annotations

import streamlit as st

PAGES = (
    "Overview",
    "Architecture",
    "Environment Status",
)


def render_sidebar(app_name: str, app_env: str) -> str:
    """Render sidebar navigation and return the selected section name."""
    with st.sidebar:
        st.title(app_name)
        st.caption(f"Cycle 2 Architecture | Env: `{app_env}`")
        st.divider()
        selected_page = st.radio(
            "Workspace Navigation",
            options=PAGES,
            index=0,
        )
        st.divider()
        st.caption(
            "Planned integrations (SQLite, Gemini, ChromaDB, RAG, Gnani) "
            "are scaffolded for upcoming cycles."
        )
    return selected_page
