"""Notes placeholder view for NEXORA AI (Cycle 3)."""

from __future__ import annotations

import streamlit as st

from components.layout import render_empty_state, render_page_intro
from services.workspace_service import WorkspaceStatus


def render_notes_page(status: WorkspaceStatus) -> None:
    """Render the personal Notes placeholder workspace."""
    render_page_intro(
        title="Notes",
        description=(
            "Capture personal study notes, meeting takeaways, and reference snippets "
            "inside your workspace."
        ),
        placeholder_note=(
            "Placeholder UI (Cycle 3): Note creation and local SQLite persistence "
            "will be enabled in an upcoming cycle."
        ),
    )

    left_col, right_col = st.columns(2)
    with left_col:
        render_empty_state(
            title="No Saved Notes Yet",
            message=(
                "Your saved notes and tags will appear here once note CRUD is "
                "connected. SQLite status: "
                f"{status.sqlite_status.get('status', 'Ready')} "
                f"(Workspace #{status.workspace_id or '-'})."
            ),
            next_step="SQLite notes storage (`database/sqlite_manager.py`)",
        )

    with right_col:
        with st.container(border=True):
            st.markdown("#### Note Editor (Preview)")
            st.text_input(
                "Note Title",
                placeholder="e.g., Cycle 3 Architecture Notes",
                disabled=True,
            )
            st.text_area(
                "Note Content",
                placeholder="Note editing and saving will be enabled after SQLite setup.",
                height=140,
                disabled=True,
            )
            st.button(
                "Save Note (Coming Soon)",
                disabled=True,
                use_container_width=True,
            )
