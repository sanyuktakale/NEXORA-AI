"""AI Tools placeholder view for NEXORA AI (Cycle 3)."""

from __future__ import annotations

import streamlit as st

from components.layout import render_environment_status, render_page_intro
from services.workspace_service import WorkspaceStatus


def render_ai_tools_page(status: WorkspaceStatus) -> None:
    """Render the AI Tools catalog placeholder view."""
    render_page_intro(
        title="AI Tools",
        description=(
            "Focused AI utilities built on top of your notes, documents, and "
            "workspace services."
        ),
        placeholder_note=(
            "Placeholder UI (Cycle 3): Individual AI tools are scaffolded here "
            "and will become interactive once backend services are connected."
        ),
    )

    tools = (
        (
            "Document Summarizer",
            "Generate concise summaries of long notes or uploaded files.",
            "AIService + KnowledgeService",
        ),
        (
            "Key Takeaways & Action Items",
            "Extract structured bullet points and follow-ups from text.",
            "AIService",
        ),
        (
            "Study Flashcards Generator",
            "Turn personal notes into review questions and answers.",
            "AIService + SQLiteManager",
        ),
        (
            "Voice Note Formatter",
            "Clean up raw speech transcripts into structured Markdown notes.",
            "SpeechService + AIService",
        ),
    )

    for row_start in range(0, len(tools), 2):
        cols = st.columns(2)
        for col, (name, desc, backend) in zip(cols, tools[row_start : row_start + 2]):
            with col:
                with st.container(border=True):
                    st.markdown(f"#### {name}")
                    st.write(desc)
                    st.caption(f"Planned backend: {backend}")
                    st.button(
                        "Coming Soon",
                        key=f"tool_btn_{name}",
                        disabled=True,
                        use_container_width=True,
                    )

    with st.expander("Environment & Placeholder Service Status"):
        render_environment_status(status)
