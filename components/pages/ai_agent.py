"""Controlled AI Agent UI section for NEXORA AI (Cycle 13)."""

from __future__ import annotations

import streamlit as st

from config.settings import get_settings
from database.sqlite_manager import SQLiteManager
from database.vector_store import VectorStoreManager
from services.agent_service import (
    MAX_AGENT_REQUEST_CHARS,
    AgentError,
    AgentResponse,
    AgentService,
    AgentToolTrace,
)
from services.ai_service import AIService, AIServiceError
from services.ai_tools_service import AIToolsService
from services.embedding_service import EmbeddingService
from services.semantic_search_service import SemanticSearchService
from services.workspace_service import WorkspaceStatus

AGENT_RESPONSE_KEY = "nexora_ai_agent_last_response"
AGENT_ERROR_KEY = "nexora_ai_agent_last_error"
AGENT_TRACES_KEY = "nexora_ai_agent_last_traces"
AGENT_CONFIRMED_KEY = "nexora_ai_agent_confirmed_tools"


def _get_agent_service(provided: AgentService | None) -> AgentService:
    """Return injected `AgentService` or construct one reusing shared services."""
    if provided is not None:
        return provided
    settings = get_settings()
    ai_service = AIService(settings)
    ai_tools_service = AIToolsService(ai_service)
    search_service = SemanticSearchService(
        SQLiteManager(settings.sqlite_db_path),
        VectorStoreManager(settings.chroma_db_path),
        EmbeddingService(model_name=settings.embedding_model),
        default_top_k=settings.search_top_k,
    )
    return AgentService(ai_service, ai_tools_service, search_service)


def _clear_agent_state() -> None:
    """Clear stored agent response, error, traces, and pending confirmations."""
    st.session_state.pop(AGENT_RESPONSE_KEY, None)
    st.session_state.pop(AGENT_ERROR_KEY, None)
    st.session_state.pop(AGENT_TRACES_KEY, None)
    st.session_state.pop(AGENT_CONFIRMED_KEY, None)


def _render_traces(traces: tuple[AgentToolTrace, ...] | list[AgentToolTrace]) -> None:
    """Render tool selection, execution status, and safety outcomes clearly."""
    if not traces:
        return
    st.markdown("##### Tool Execution Trace")
    for trace in traces:
        badge = {
            "completed": "Completed",
            "failed": "Failed",
            "rejected": "Rejected",
            "blocked_limit": "Blocked (Limit)",
            "confirmation_required": "Awaiting Confirmation",
        }.get(trace.status, trace.status)
        with st.container(border=True):
            header = f"Step {trace.step}: `{trace.tool_name}` — **{badge}**"
            if trace.duration_ms:
                header += f" ({trace.duration_ms:.1f} ms)"
            st.markdown(header)
            if trace.reason:
                st.caption(f"Reason: {trace.reason}")
            if trace.safe_summary:
                st.write(trace.safe_summary)
            if trace.injection_flagged:
                st.warning(
                    "Retrieved content contained instruction-like text that was neutralized."
                )
            if trace.error_message:
                st.error(trace.error_message)


def render_ai_agent_panel(
    status: WorkspaceStatus,
    agent_service: AgentService | None = None,
) -> None:
    """Render the controlled AI Agent tab inside AI Tools."""
    service = _get_agent_service(agent_service)
    approved_tools = service.list_tools()

    st.markdown("#### Controlled AI Agent")
    st.write(
        "Submit a task and let NEXORA's controlled agent decide whether to answer "
        "directly or invoke approved internal tools (summarization, grammar "
        "improvement, action-item extraction, and workspace document search)."
    )
    st.caption(
        f"Max tool calls per request: `{service.max_tool_calls}` | "
        f"Approved tools: `{len(approved_tools)}` | "
        "No shell, Python eval, SQL, or external actions permitted."
    )

    with st.expander("Approved Agent Tools & Security Boundaries"):
        for spec in approved_tools:
            st.markdown(f"- **`{spec.name}`**: {spec.purpose}")
        st.caption(
            "All model-selected tool names and JSON arguments are strictly validated "
            "before execution. Retrieved document content is isolated as untrusted data "
            "and cannot redefine instructions or permissions."
        )

    with st.container(border=True):
        with st.form("ai_agent_form"):
            request_text = st.text_area(
                "Agent Request",
                key="agent_request_input",
                height=140,
                placeholder=(
                    "e.g., Search my indexed documents for ChromaDB limits and summarize them, "
                    "or extract action items from these meeting notes..."
                ),
                help=f"Maximum {MAX_AGENT_REQUEST_CHARS:,} characters.",
            )
            submitted = st.form_submit_button(
                "Run Controlled AI Agent",
                type="primary",
                disabled=not service.is_configured,
                use_container_width=True,
            )

    status_slot = st.empty()

    if submitted:
        st.session_state.pop(AGENT_ERROR_KEY, None)
        st.session_state.pop(AGENT_RESPONSE_KEY, None)
        st.session_state.pop(AGENT_TRACES_KEY, None)
        st.session_state.pop(AGENT_CONFIRMED_KEY, None)

        def _update_status(msg: str) -> None:
            status_slot.info(msg)

        try:
            with st.spinner("Running controlled AI Agent..."):
                response = service.run(
                    request_text,
                    workspace_id=status.workspace_id,
                    user_id=status.user_id,
                    on_status=_update_status,
                )
            status_slot.empty()
            st.session_state[AGENT_RESPONSE_KEY] = response
            st.session_state[AGENT_TRACES_KEY] = response.traces
        except (AgentError, AIServiceError) as exc:
            status_slot.empty()
            st.session_state[AGENT_ERROR_KEY] = str(exc)
            if isinstance(exc, AgentError) and exc.traces:
                st.session_state[AGENT_TRACES_KEY] = exc.traces

    # Handle explicit user confirmation if a consequential tool pauses for approval.
    saved_response = st.session_state.get(AGENT_RESPONSE_KEY)
    if (
        isinstance(saved_response, AgentResponse)
        and saved_response.status == "confirmation_required"
        and saved_response.pending_confirmation is not None
    ):
        pending = saved_response.pending_confirmation
        st.warning(
            f"Confirmation required before executing `{pending.tool_name}`: "
            f"{pending.reason or 'Consequential action requested.'}"
        )
        conf_col1, conf_col2 = st.columns(2)
        with conf_col1:
            if st.button(
                f"Confirm `{pending.tool_name}`",
                key="agent_confirm_tool_btn",
                type="primary",
                use_container_width=True,
            ):
                confirmed = list(st.session_state.get(AGENT_CONFIRMED_KEY, []))
                confirmed.append(pending.tool_name)
                st.session_state[AGENT_CONFIRMED_KEY] = confirmed
                try:
                    with st.spinner(f"Executing confirmed tool `{pending.tool_name}`..."):
                        confirmed_resp = service.run(
                            saved_response.request,
                            workspace_id=status.workspace_id,
                            user_id=status.user_id,
                            confirmed_tools=confirmed,
                            on_status=lambda msg: status_slot.info(msg),
                        )
                    status_slot.empty()
                    st.session_state[AGENT_RESPONSE_KEY] = confirmed_resp
                    st.session_state[AGENT_TRACES_KEY] = confirmed_resp.traces
                except (AgentError, AIServiceError) as exc:
                    status_slot.empty()
                    st.session_state[AGENT_ERROR_KEY] = str(exc)
        with conf_col2:
            st.button(
                "Cancel Action",
                key="agent_cancel_confirm_btn",
                on_click=_clear_agent_state,
                use_container_width=True,
            )

    error_slot = st.empty()
    active_error = st.session_state.get(AGENT_ERROR_KEY)
    if active_error:
        error_slot.error(str(active_error))

    saved_response = st.session_state.get(AGENT_RESPONSE_KEY)
    saved_traces = st.session_state.get(AGENT_TRACES_KEY)

    if isinstance(saved_response, AgentResponse) and saved_response.status == "completed":
        with st.container(border=True):
            tools_label = (
                ", ".join(f"`{t}`" for t in saved_response.used_tools)
                if saved_response.used_tools
                else "None (Direct Response)"
            )
            st.markdown("#### Agent Response")
            st.caption(
                f"Tools Used: {tools_label} | Calls: `{saved_response.tool_calls_used}/{saved_response.max_tool_calls}` | "
                f"Model: `{saved_response.model}`"
            )
            if saved_response.injection_warning:
                st.warning(saved_response.injection_warning)
            st.markdown(saved_response.answer)

            if saved_response.retrieved_sources:
                with st.expander("Retrieved Document Sources (Sanitized)"):
                    for idx, src in enumerate(saved_response.retrieved_sources, start=1):
                        st.markdown(
                            f"**{idx}. {src.get('document_name', '')}** — "
                            f"Page {src.get('page_number', '?')} | Chunk `{src.get('chunk_id', '')}` | "
                            f"Score `{float(src.get('relevance_score', 0.0)):.3f}`"
                        )
                        st.write(str(src.get("excerpt", "")))

        if saved_traces:
            _render_traces(saved_traces)

        st.button(
            "Clear Agent Result",
            key="agent_clear_btn",
            on_click=_clear_agent_state,
        )
    elif saved_traces:
        _render_traces(saved_traces)
    elif not active_error:
        st.info(
            "Enter a task above and click **Run Controlled AI Agent**. The agent will "
            "display each approved tool it selects."
        )
