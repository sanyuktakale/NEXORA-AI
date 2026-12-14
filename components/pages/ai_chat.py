"""Gemini-powered AI Chat view for NEXORA AI (Cycle 6)."""

from __future__ import annotations

import streamlit as st

from components.layout import render_empty_state, render_page_intro
from config.settings import get_settings
from services.ai_service import AIService, AIServiceError, MAX_INPUT_CHARS
from services.ai_service import AIService, AIServiceError
from services.workspace_service import WorkspaceStatus

CHAT_HISTORY_KEY = "nexora_ai_chat_history"
CHAT_ERROR_KEY = "nexora_ai_chat_error"
CHAT_VERIFIED_MODEL_KEY = "nexora_ai_chat_verified_model"
CHAT_TRUNCATED_KEY = "nexora_ai_chat_truncated"


def _get_ai_service(provided: AIService | None) -> AIService:
    """Return the injected `AIService` or create one from current settings."""
    if provided is not None:
        return provided
    return AIService(get_settings())


def _init_chat_state() -> list[dict[str, str]]:
    """Ensure in-session chat history exists as a list of role/content dicts."""
    history = st.session_state.get(CHAT_HISTORY_KEY)
    if not isinstance(history, list):
        history = []
        st.session_state[CHAT_HISTORY_KEY] = history
    return history


def reset_chat_conversation() -> None:
    """Clear the active session conversation history, verification, and error banner."""
    st.session_state[CHAT_HISTORY_KEY] = []
    st.session_state.pop(CHAT_ERROR_KEY, None)
    st.session_state.pop(CHAT_VERIFIED_MODEL_KEY, None)
    st.session_state.pop(CHAT_TRUNCATED_KEY, None)
    """Clear the active session conversation history and error banner."""
    st.session_state[CHAT_HISTORY_KEY] = []
    st.session_state.pop(CHAT_ERROR_KEY, None)


def render_ai_chat_page(
    status: WorkspaceStatus,
    ai_service: AIService | None = None,
) -> None:
    """Render the interactive Gemini AI Chat workspace."""
    render_page_intro(
        title="AI Chat",
        description=(
            "Converse with NEXORA AI powered by Google Gemini for simple "
            "explanations, structured answers, and brainstorming."
        ),
    )

    service = _get_ai_service(ai_service)
    history = _init_chat_state()
    has_active_error = bool(st.session_state.get(CHAT_ERROR_KEY))
    verified_model = st.session_state.get(CHAT_VERIFIED_MODEL_KEY)

    top_left, top_right = st.columns([3, 1])
    with top_left:
        if not service.is_configured:
            st.caption("Gemini Status: API key missing (`GEMINI_API_KEY` not set)")
        elif verified_model:
            st.caption(
                f"Gemini Status: Verified (`{verified_model}`) | "
                "General chat mode (no document RAG in Cycle 6)"
            )
        else:
            st.caption(
                f"Gemini Key: Configured (`{service.model_name}`, awaiting live request) | "
                "General chat mode (no document RAG in Cycle 6)"
            )

    top_left, top_right = st.columns([3, 1])
    with top_left:
        if service.is_configured:
            st.caption(
                f"Gemini Status: Connected (`{service.model_name}`) | "
                "General chat mode (no document RAG in Cycle 6)"
            )
        else:
            st.caption("Gemini Status: API key missing (`GEMINI_API_KEY` not set)")
    with top_right:
        st.button(
            "New Conversation",
            key="ai_chat_new_conversation",
            disabled=not history and not has_active_error,
            on_click=reset_chat_conversation,
            use_container_width=True,
        )

    if not service.is_configured:
        st.warning(
            "Gemini API key is not configured. Copy `.env.example` to `.env`, "
            "add your `GEMINI_API_KEY`, and restart Streamlit to enable AI Chat."
        )

    # Render errors through a single placeholder so stale errors are never duplicated.
    error_slot = st.empty()
    last_error = st.session_state.get(CHAT_ERROR_KEY)
    if last_error:
        error_slot.error(str(last_error))

    if not history:
        render_empty_state(
            title="Start a Conversation",
            message=(
                "Ask a technical question, request a clear breakdown, or brainstorm "
                "ideas. Note: uploaded documents and notes are not searched by AI "
                "yet in Cycle 6."
            ),
            next_step="Ask anything below (Cycle 6 general Gemini chat)",

    if not service.is_configured:
        st.warning(
            "Gemini API key is not configured. Copy `.env.example` to `.env`, "
            "add your `GEMINI_API_KEY`, and restart Streamlit to enable AI Chat."
        )
    else:
        for message in history:
            role = message.get("role", "assistant")
            content = message.get("content", "")
            with st.chat_message(role):
                st.markdown(content)
        if st.session_state.get(CHAT_TRUNCATED_KEY):
            st.info(
                "Note: The last response reached the output token limit and may be "
                "incomplete. Ask 'continue' to see more."
            )

    # Render errors through a single placeholder so stale errors are never duplicated.
    error_slot = st.empty()
    last_error = st.session_state.get(CHAT_ERROR_KEY)
    if last_error:
        error_slot.error(str(last_error))

    if not history:
        render_empty_state(
            title="Start a Conversation",
            message=(
                "Ask a technical question, request a clear breakdown, or brainstorm "
                "ideas. Note: uploaded documents and notes are not searched by AI "
                "yet in Cycle 6."
            ),
            next_step="Ask anything below (Cycle 6 general Gemini chat)",
        )
    else:
        for message in history:
            role = message.get("role", "assistant")
            content = message.get("content", "")
            with st.chat_message(role):
                st.markdown(content)

    prompt = st.chat_input(
        "Ask NEXORA AI a question..."
        if service.is_configured
        else "Configure GEMINI_API_KEY in .env to enable AI Chat.",
        max_chars=MAX_INPUT_CHARS,
        disabled=not service.is_configured,
    )

    if prompt is None:
        return

    clean_prompt = prompt.strip()
    if not clean_prompt:
        st.warning("Please enter a non-empty message before sending.")
        return

    # Clear any prior error before sending the new request, then rerun once
    # after state updates so New Conversation and the single error/reply sync.
    st.session_state.pop(CHAT_ERROR_KEY, None)
    st.session_state.pop(CHAT_TRUNCATED_KEY, None)
    error_slot.empty()

    prior_history = list(history)
    with st.chat_message("user"):
        st.markdown(clean_prompt)

    try:
        with st.spinner("Generating response with Gemini..."):
            reply = service.send_message(clean_prompt, history=prior_history)
    except AIServiceError as exc:
        st.session_state[CHAT_ERROR_KEY] = str(exc)
        st.session_state.pop(CHAT_VERIFIED_MODEL_KEY, None)
        st.rerun()
        return

    if reply.from_api:
        st.session_state[CHAT_VERIFIED_MODEL_KEY] = reply.model
    if reply.truncated:
        st.session_state[CHAT_TRUNCATED_KEY] = True

        st.rerun()
        return

    history.append({"role": "user", "content": clean_prompt})
    history.append({"role": "assistant", "content": reply.text})
    st.rerun()
