"""Authentication Sign-In and Registration view for NEXORA AI (Cycle 14)."""

from __future__ import annotations

import streamlit as st

from components.layout import render_page_intro
from components.navigation import NAV_STATE_KEY, PAGES
from database.sqlite_manager import DatabaseError
from services.auth_service import AuthError, AuthService
from services.workspace_service import WorkspaceService

AUTH_SESSION_TOKEN_KEY = "nexora_auth_session_token"
AUTH_NOTICE_KEY = "nexora_auth_notice"
AUTH_LOGIN_ERROR_KEY = "nexora_auth_login_error"
AUTH_REGISTER_ERROR_KEY = "nexora_auth_register_error"
AUTH_REGISTER_SUCCESS_KEY = "nexora_auth_register_success"

_STATIC_CLEAR_KEYS: tuple[str, ...] = (
    AUTH_SESSION_TOKEN_KEY,
    AUTH_LOGIN_ERROR_KEY,
    AUTH_REGISTER_ERROR_KEY,
    AUTH_REGISTER_SUCCESS_KEY,
    "nexora_ai_chat_history",
    "nexora_ai_chat_error",
    "nexora_voice_transcript_text",
    "nexora_voice_last_transcription_meta",
    "nexora_voice_stt_error",
    "nexora_voice_stt_info",
    "nexora_voice_ai_error",
    "nexora_voice_ai_response",
    "nexora_ai_agent_last_response",
    "nexora_ai_agent_last_error",
    "nexora_ai_agent_last_traces",
    "nexora_ai_agent_confirmed_tools",
    "nexora_rag_last_result",
    "nexora_rag_last_error",
    "nexora_semantic_search_result",
    "nexora_semantic_search_error",
    "nexora_selected_note_id",
    "nexora_confirm_delete_note_id",
    "nexora_confirm_delete_doc_id",
    "nexora_notes_flash",
    "nexora_documents_flash",
    "nexora_visited_pages",
    "nexora_page_visits_count",
)


def clear_user_workspace_session_state(*, preserve_notice: bool = False) -> None:
    """Erase active session tokens and cached private workspace UI state."""
    for key in _STATIC_CLEAR_KEYS:
        st.session_state.pop(key, None)
    for key in list(st.session_state.keys()):
        if isinstance(key, str) and key.startswith("nexora_ai_tool_"):
            st.session_state.pop(key, None)
    if not preserve_notice:
        st.session_state.pop(AUTH_NOTICE_KEY, None)
    st.session_state[NAV_STATE_KEY] = PAGES[0]


def render_auth_page(
    auth_service: AuthService,
    workspace_service: WorkspaceService | None = None,
) -> None:
    """Render the login and account creation gate before private pages open."""
    render_page_intro(
        title="Sign In to NEXORA AI",
        description=(
            "Sign in or create a personal account to access your isolated notes, "
            "documents, vector index, AI Chat, Voice Assistant, and AI Tools."
        ),
    )

    notice = st.session_state.pop(AUTH_NOTICE_KEY, None)
    if notice:
        st.warning(str(notice))

    reg_success = st.session_state.pop(AUTH_REGISTER_SUCCESS_KEY, None)
    if reg_success:
        st.success(str(reg_success))

    login_tab, register_tab = st.tabs(["Sign In", "Create Account"])

    with login_tab:
        with st.container(border=True):
            st.markdown("#### Sign In")
            with st.form("nexora_login_form", clear_on_submit=False):
                identifier = st.text_input(
                    "Username or Email",
                    key="auth_login_identifier",
                    placeholder="e.g., sanyukta or sanyukta@example.com",
                )
                password = st.text_input(
                    "Password",
                    type="password",
                    key="auth_login_password",
                    placeholder="Enter your password",
                )
                login_submitted = st.form_submit_button(
                    "Sign In",
                    type="primary",
                    use_container_width=True,
                )

        if login_submitted:
            st.session_state.pop(AUTH_LOGIN_ERROR_KEY, None)
            try:
                login_res = auth_service.login(identifier, password)
                if workspace_service is not None:
                    workspace_service.ensure_user_workspace(
                        login_res.user.id,
                        display_name=login_res.user.display_name,
                    )
                clear_user_workspace_session_state()
                st.session_state[AUTH_SESSION_TOKEN_KEY] = login_res.token
                st.session_state[NAV_STATE_KEY] = PAGES[0]
                st.rerun()
            except (AuthError, DatabaseError) as exc:
                st.session_state[AUTH_LOGIN_ERROR_KEY] = str(exc)

        login_error = st.session_state.get(AUTH_LOGIN_ERROR_KEY)
        if login_error:
            st.error(str(login_error))

    with register_tab:
        with st.container(border=True):
            st.markdown("#### Create a Personal Account")
            with st.form("nexora_register_form", clear_on_submit=False):
                reg_username = st.text_input(
                    "Username",
                    key="auth_reg_username",
                    max_chars=32,
                    placeholder="lowercase letters, numbers, `.`, `_`, `-` (min 3 chars)",
                )
                reg_email = st.text_input(
                    "Email",
                    key="auth_reg_email",
                    max_chars=254,
                    placeholder="name@example.com",
                )
                reg_display_name = st.text_input(
                    "Display Name (optional)",
                    key="auth_reg_display_name",
                    max_chars=80,
                    placeholder="Shown inside your personal workspace",
                )
                reg_password = st.text_input(
                    "Password",
                    type="password",
                    key="auth_reg_password",
                    max_chars=128,
                    placeholder="Min 8 chars, including a letter and number",
                )
                reg_confirm = st.text_input(
                    "Confirm Password",
                    type="password",
                    key="auth_reg_confirm",
                    max_chars=128,
                    placeholder="Re-enter your password",
                )
                register_submitted = st.form_submit_button(
                    "Create Account",
                    type="primary",
                    use_container_width=True,
                )

        if register_submitted:
            st.session_state.pop(AUTH_REGISTER_ERROR_KEY, None)
            if reg_password != reg_confirm:
                st.session_state[AUTH_REGISTER_ERROR_KEY] = (
                    "Passwords do not match. Please enter the same password twice."
                )
            else:
                try:
                    created_user = auth_service.register_user(
                        reg_username,
                        reg_email,
                        reg_password,
                        display_name=reg_display_name,
                    )
                    st.session_state[AUTH_REGISTER_SUCCESS_KEY] = (
                        f"Account created for `@{created_user.username}`. "
                        "Switch to the Sign In tab to log in."
                    )
                    st.rerun()
                except (AuthError, DatabaseError) as exc:
                    st.session_state[AUTH_REGISTER_ERROR_KEY] = str(exc)

        reg_error = st.session_state.get(AUTH_REGISTER_ERROR_KEY)
        if reg_error:
            st.error(str(reg_error))

    with st.expander("Security & Data Isolation Overview"):
        st.markdown(
            """
- **Password Storage:** Passwords are salted and hashed with OpenSSL `scrypt` (`N=16384`, `r=8`, `p=1`) and verified via constant-time `hmac.compare_digest`. Plaintext passwords are never stored or logged.
- **Session Handling:** Active sessions use random opaque tokens verified by `HMAC-SHA256` digest in SQLite (`user_sessions`) with expiry and server-side revocation on logout.
- **Workspace Isolation:** Each user operates in an isolated SQLite workspace (`user_id`), partitioned document storage, and user-filtered ChromaDB retrieval.
- **Legacy Pre-Auth Records:** Any records created before Cycle 14 remain quarantined (`user_id IS NULL`) and are never silently assigned to a newly registered account.
            """
        )
