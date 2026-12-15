"""Gemini-powered AI Productivity Tools view for NEXORA AI (Cycle 12)."""

from __future__ import annotations

import streamlit as st

from components.layout import render_page_intro, render_summary_card
from components.pages.ai_agent import _get_agent_service, render_ai_agent_panel
from config.settings import get_settings
from services.agent_service import AgentService
from services.ai_service import AIService, AIServiceError
from services.ai_tools_service import (
    ACTION_STYLE_OPTIONS,
    EMAIL_TONE_OPTIONS,
    GRAMMAR_FOCUS_OPTIONS,
    MEETING_STYLE_OPTIONS,
    REWRITE_FORMAT_OPTIONS,
    REWRITE_TONE_OPTIONS,
    SUMMARY_FORMAT_OPTIONS,
    SUMMARY_LENGTH_OPTIONS,
    AIToolResult,
    AIToolsService,
    AIToolSpec,
    AIToolValidationError,
)
from services.workspace_service import WorkspaceStatus


def _result_state_key(tool_key: str) -> str:
    return f"nexora_ai_tool_result_{tool_key}"


def _error_state_key(tool_key: str) -> str:
    return f"nexora_ai_tool_error_{tool_key}"


def _edit_state_key(tool_key: str) -> str:
    return f"nexora_ai_tool_edit_{tool_key}"


def _get_tools_service(provided: AIToolsService | None) -> AIToolsService:
    """Return the injected `AIToolsService` or construct one sharing `AIService`."""
    if provided is not None:
        return provided
    return AIToolsService(AIService(get_settings()))


def _reset_tool_edit(tool_key: str) -> None:
    """Restore the editable draft back to the latest generated Gemini output."""
    saved = st.session_state.get(_result_state_key(tool_key))
    if isinstance(saved, AIToolResult):
        st.session_state[_edit_state_key(tool_key)] = saved.output_text


def _clear_tool_state(tool_key: str) -> None:
    """Clear stored output, error state, and edited text for one tool."""
    st.session_state.pop(_result_state_key(tool_key), None)
    st.session_state.pop(_error_state_key(tool_key), None)
    st.session_state.pop(_edit_state_key(tool_key), None)


def _render_tool_options(tool_key: str) -> dict[str, object]:
    """Render tool-specific form controls and return the selected options dict."""
    if tool_key == "text_summarizer":
        col1, col2 = st.columns(2)
        with col1:
            summary_format = st.selectbox(
                "Summary Format",
                options=list(SUMMARY_FORMAT_OPTIONS),
                key=f"tool_opt_{tool_key}_format",
            )
        with col2:
            summary_length = st.selectbox(
                "Summary Length",
                options=list(SUMMARY_LENGTH_OPTIONS),
                key=f"tool_opt_{tool_key}_length",
            )
        return {"summary_format": summary_format, "summary_length": summary_length}

    if tool_key == "email_generator":
        col1, col2 = st.columns(2)
        with col1:
            recipient = st.text_input(
                "Recipient / Audience (optional)",
                max_chars=150,
                placeholder="e.g., Project Lead, Hiring Manager, Client",
                key=f"tool_opt_{tool_key}_recipient",
            )
        with col2:
            tone = st.selectbox(
                "Tone",
                options=list(EMAIL_TONE_OPTIONS),
                key=f"tool_opt_{tool_key}_tone",
            )
        subject_hint = st.text_input(
            "Subject Hint (optional)",
            max_chars=150,
            placeholder="e.g., Sprint status update and timeline request",
            key=f"tool_opt_{tool_key}_subject_hint",
        )
        return {"recipient": recipient, "tone": tone, "subject_hint": subject_hint}

    if tool_key == "grammar_improver":
        col1, col2 = st.columns([2, 1])
        with col1:
            focus = st.selectbox(
                "Improvement Focus",
                options=list(GRAMMAR_FOCUS_OPTIONS),
                key=f"tool_opt_{tool_key}_focus",
            )
        with col2:
            include_notes = st.checkbox(
                "List key corrections",
                value=True,
                key=f"tool_opt_{tool_key}_include_notes",
            )
        return {"focus": focus, "include_notes": include_notes}

    if tool_key == "action_item_extractor":
        output_style = st.selectbox(
            "Output Layout",
            options=list(ACTION_STYLE_OPTIONS),
            key=f"tool_opt_{tool_key}_style",
        )
        return {"output_style": output_style}

    if tool_key == "meeting_notes_generator":
        col1, col2 = st.columns(2)
        with col1:
            meeting_title = st.text_input(
                "Meeting Title (optional)",
                max_chars=150,
                placeholder="e.g., Weekly Architecture Sync",
                key=f"tool_opt_{tool_key}_title",
            )
        with col2:
            note_style = st.selectbox(
                "Notes Style",
                options=list(MEETING_STYLE_OPTIONS),
                key=f"tool_opt_{tool_key}_style",
            )
        return {"meeting_title": meeting_title, "note_style": note_style}

    # content_rewriter
    col1, col2 = st.columns(2)
    with col1:
        target_tone = st.selectbox(
            "Target Tone",
            options=list(REWRITE_TONE_OPTIONS),
            key=f"tool_opt_{tool_key}_tone",
        )
    with col2:
        target_format = st.selectbox(
            "Output Structure",
            options=list(REWRITE_FORMAT_OPTIONS),
            key=f"tool_opt_{tool_key}_format",
        )
    return {"target_tone": target_tone, "target_format": target_format}


def _render_tool_tab(spec: AIToolSpec, tools_service: AIToolsService) -> None:
    """Render one tool's form, validation/API error feedback, and editable result."""
    st.markdown(f"#### {spec.name}")
    st.write(spec.description)

    with st.container(border=True):
        with st.form(f"ai_tool_form_{spec.key}"):
            options = _render_tool_options(spec.key)
            source_text = st.text_area(
                spec.input_label,
                key=f"tool_input_{spec.key}",
                height=170,
                placeholder=spec.input_placeholder,
                help=(
                    f"Enter 1 to {tools_service.max_input_chars:,} characters. "
                    "Only your provided text is processed."
                ),
            )
            st.caption(
                f"Maximum input length: `{tools_service.max_input_chars:,}` characters."
            )
            submitted = st.form_submit_button(
                f"Generate {spec.name} Output",
                type="primary",
                disabled=not tools_service.is_configured,
                use_container_width=True,
            )

    result_key = _result_state_key(spec.key)
    error_key = _error_state_key(spec.key)
    edit_key = _edit_state_key(spec.key)

    if submitted:
        # Clear previous error, result, and stale edits before starting a new run.
        st.session_state.pop(error_key, None)
        st.session_state.pop(result_key, None)
        st.session_state.pop(edit_key, None)
        try:
            with st.spinner(f"Running {spec.name} with Gemini..."):
                result = tools_service.run_tool(spec.key, source_text, options=options)
            st.session_state[result_key] = result
            st.session_state[edit_key] = result.output_text
        except (AIToolValidationError, AIServiceError) as exc:
            st.session_state[error_key] = str(exc)

    error_slot = st.empty()
    active_error = st.session_state.get(error_key)
    if active_error:
        error_slot.error(str(active_error))

    saved_result = st.session_state.get(result_key)
    if isinstance(saved_result, AIToolResult):
        with st.container(border=True):
            st.markdown("#### Generated Output")
            st.caption(
                f"Tool: **{saved_result.tool_name}** | Model: `{saved_result.model}` | "
                f"Input: `{saved_result.input_char_count:,}` chars"
            )
            st.info(saved_result.disclaimer)

            if edit_key not in st.session_state:
                st.session_state[edit_key] = saved_result.output_text

            edited_text = st.text_area(
                "Edit Result Before Using",
                key=edit_key,
                height=220,
                help="Refine wording, fill placeholders like [Recipient Name], or adjust formatting before copying.",
            )

            with st.expander("Formatted Preview", expanded=False):
                st.markdown(edited_text)

            st.markdown("**Copy Result** *(click the copy button in the top-right corner)*")
            st.code(edited_text, language="markdown")

            action_cols = st.columns(3)
            with action_cols[0]:
                st.button(
                    "Reset Edits",
                    key=f"tool_reset_{spec.key}",
                    on_click=_reset_tool_edit,
                    args=(spec.key,),
                    use_container_width=True,
                )
            with action_cols[1]:
                st.download_button(
                    "Download (.md)",
                    data=edited_text,
                    file_name=f"nexora_{spec.key}.md",
                    mime="text/markdown",
                    key=f"tool_download_{spec.key}",
                    use_container_width=True,
                )
            with action_cols[2]:
                st.button(
                    "Clear Result",
                    key=f"tool_clear_{spec.key}",
                    on_click=_clear_tool_state,
                    args=(spec.key,),
                    use_container_width=True,
                )
    elif not active_error:
        st.info(
            f"Fill in your input above and click **Generate {spec.name} Output** "
            "to create an editable draft."
        )


def render_ai_tools_page(
    status: WorkspaceStatus,
    tools_service: AIToolsService | None = None,
    agent_service: AgentService | None = None,
) -> None:
    """Render the interactive Cycle 12–13 AI Productivity Tools and Agent workspace."""
    render_page_intro(
        title="AI Tools",
        description=(
            "Single-turn productivity utilities and a controlled AI Agent powered by "
            "NEXORA's shared Gemini service: summarize text, draft emails, polish "
            "grammar, extract action items, generate meeting notes, rewrite content, "
            "or let the AI Agent select approved internal tools."
        ),
    )

    service = _get_tools_service(tools_service)
    tool_specs = service.list_tools()
    resolved_agent = _get_agent_service(agent_service)

    stat_cols = st.columns(3)
    with stat_cols[0]:
        render_summary_card(
            label="Gemini AI",
            value="Ready" if service.is_configured else "Key Missing",
            delta=f"Model: {service.model_name}",
            caption="Reuses `AIService` client & error handling from `.env`.",
        )
    with stat_cols[1]:
        render_summary_card(
            label="Productivity Tools",
            value=f"{len(tool_specs)} Active",
            delta="Single-turn templates",
            caption="Summarizer, Email, Grammar, Action Items, Meeting Notes, Rewriter.",
        )
    with stat_cols[2]:
        render_summary_card(
            label="Input Guardrails",
            value=f"{service.max_input_chars:,} chars",
            delta="Editable & copy-ready",
            caption="Drafts stay local; no external sending or unverified fact claims.",
        )

    if not service.is_configured:
        st.warning(
            "Gemini API key is not configured. Copy `.env.example` to `.env`, "
            "add your `GEMINI_API_KEY`, and restart Streamlit to enable AI Tools."
        )

    tabs = st.tabs([spec.name for spec in tool_specs] + ["AI Agent"])
    for tab, spec in zip(tabs[: len(tool_specs)], tool_specs):
        with tab:
            _render_tool_tab(spec, service)
    with tabs[-1]:
        render_ai_agent_panel(status, agent_service=resolved_agent)
