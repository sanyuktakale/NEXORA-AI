"""Page views registry for NEXORA AI Cycle 3 navigation."""

from __future__ import annotations

from collections.abc import Callable

from components.pages.ai_agent import render_ai_agent_panel
from components.pages.ai_chat import render_ai_chat_page
from components.pages.ai_tools import render_ai_tools_page
from components.pages.ask_documents import render_ask_documents_page
from components.pages.auth import (
    AUTH_SESSION_TOKEN_KEY,
    clear_user_workspace_session_state,
    render_auth_page,
)
from components.pages.documents import render_documents_page
from components.pages.home import render_home_page
from components.pages.notes import render_notes_page
from components.pages.semantic_search import (
    render_semantic_search_panel,
    render_source_document_actions,
)
from components.pages.voice_assistant import render_voice_assistant_page
from services.workspace_service import WorkspaceStatus

PageRenderer = Callable[[WorkspaceStatus], None]

PAGE_RENDERERS: dict[str, PageRenderer] = {
    "Home": render_home_page,
    "AI Chat": render_ai_chat_page,
    "My Documents": render_documents_page,
    "Notes": render_notes_page,
    "Ask My Documents": render_ask_documents_page,
    "Voice Assistant": render_voice_assistant_page,
    "AI Tools": render_ai_tools_page,
}

__all__ = [
    "AUTH_SESSION_TOKEN_KEY",
    "PAGE_RENDERERS",
    "PageRenderer",
    "clear_user_workspace_session_state",
    "render_ai_agent_panel",
    "render_ai_chat_page",
    "render_ai_tools_page",
    "render_ask_documents_page",
    "render_auth_page",
    "render_documents_page",
    "render_home_page",
    "render_notes_page",
    "render_semantic_search_panel",
    "render_source_document_actions",
    "render_voice_assistant_page",
]
