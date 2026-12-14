"""AI Chat placeholder view for NEXORA AI (Cycle 3)."""

from __future__ import annotations

import streamlit as st

from components.layout import render_empty_state, render_page_intro
from services.workspace_service import WorkspaceStatus


def render_ai_chat_page(status: WorkspaceStatus) -> None:
    """Render the AI Chat placeholder workspace without invoking an LLM."""
    render_page_intro(
        title="AI Chat",
        description=(
            "Converse with your personal AI assistant for explanations, brainstorming, "
            "and structured writing."
        ),
        placeholder_note=(
            "Placeholder UI (Cycle 3): Gemini LLM integration is not implemented yet. "
            "No AI responses are generated in this cycle."
        ),
    )

    gemini_state = (
        "API key detected in environment (service inactive in Cycle 3)"
        if status.gemini_configured
        else "Not configured in .env (optional until AI cycle)"
    )
    st.caption(f"Gemini Configuration Status: {gemini_state}")

    render_empty_state(
        title="No Active Conversation",
        message=(
            "Your conversation thread will appear here once `services/ai_service.py` "
            "is connected to Gemini in a future cycle."
        ),
        next_step="Gemini LLM integration (`services/ai_service.py`)",
    )

    with st.container(border=True):
        st.markdown("#### Planned Prompt Ideas")
        st.markdown(
            """
- Summarize key concepts from my recent project notes
- Create an outline for a topic I am studying
- Clarify technical terms in plain language
            """
        )

    st.chat_input(
        "AI Chat will be enabled once Gemini is integrated in a future cycle.",
        disabled=True,
    )
