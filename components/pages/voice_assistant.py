"""Voice Assistant placeholder view for NEXORA AI (Cycle 3)."""

from __future__ import annotations

import streamlit as st

from components.layout import render_empty_state, render_page_intro
from services.workspace_service import WorkspaceStatus


def render_voice_assistant_page(status: WorkspaceStatus) -> None:
    """Render the Voice Assistant placeholder view."""
    render_page_intro(
        title="Voice Assistant",
        description=(
            "Transcribe voice memos and interact with your knowledge workspace "
            "hands-free."
        ),
        placeholder_note=(
            "Placeholder UI (Cycle 3): Gnani speech-to-text and voice workflows "
            "are scheduled for a future cycle."
        ),
    )

    gnani_state = (
        "API key detected in environment (service inactive in Cycle 3)"
        if status.gnani_configured
        else "Not configured in .env (optional until speech cycle)"
    )
    st.caption(f"Gnani Configuration Status: {gnani_state}")

    render_empty_state(
        title="No Voice Recordings or Transcripts",
        message=(
            "Audio uploads, transcriptions, and spoken responses will appear here "
            "once `services/speech_service.py` is implemented."
        ),
        next_step="Gnani Speech Integration (`services/speech_service.py`)",
    )

    with st.container(border=True):
        st.markdown("#### Audio Input (Preview)")
        st.file_uploader(
            "Upload an audio recording (disabled in Cycle 3)",
            type=["wav", "mp3", "m4a"],
            disabled=True,
        )
