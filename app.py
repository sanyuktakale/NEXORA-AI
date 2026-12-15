"""Main Streamlit entry point for NEXORA AI."""

from __future__ import annotations

import streamlit as st

from components.layout import render_header
from components.navigation import (
    record_page_visit,
    render_sidebar,
    render_unauthenticated_sidebar,
)
from components.pages import (
    AUTH_SESSION_TOKEN_KEY,
    PAGE_RENDERERS,
    clear_user_workspace_session_state,
    render_ai_chat_page,
    render_ai_tools_page,
    render_ask_documents_page,
    render_auth_page,
    render_documents_page,
    render_home_page,
    render_notes_page,
    render_voice_assistant_page,
)
from components.pages.auth import AUTH_NOTICE_KEY
from config.settings import get_settings
from database.sqlite_manager import DatabaseError
from services.agent_service import AgentService
from services.ai_service import AIService
from services.ai_tools_service import AIToolsService
from services.auth_service import AuthService
from services.chunking_service import TextChunker
from services.document_service import DocumentService
from services.embedding_service import EmbeddingService
from services.indexing_service import VectorIndexingService
from services.notes_service import NotesService
from services.pdf_service import PDFProcessingService
from services.rag_service import RAGService
from services.semantic_search_service import SemanticSearchService
from services.speech_service import SpeechService
from services.workspace_service import WorkspaceService
from utils.helpers import get_logger

LOGGER = get_logger("nexora.app")


def main() -> None:
    """Initialize configuration, workspace services, navigation, and page views."""
    try:
        settings = get_settings()
        page_title = settings.app_name
    except Exception as exc:  # pragma: no cover - defensive startup fallback
        LOGGER.exception("Failed to load application settings: %s", exc)
        st.set_page_config(page_title="NEXORA AI", layout="wide")
        st.error(
            "Unable to load workspace configuration. Check your `.env` file "
            "and restart the application."
        )
        return

    # `st.set_page_config` must be the first Streamlit call in the script.
    st.set_page_config(
        page_title=page_title,
        layout="wide",
        initial_sidebar_state="expanded",
    )

    try:
        workspace_service = WorkspaceService(settings)
        workspace_service.initialize_storage()
        auth_service = AuthService(
            workspace_service.sqlite_manager,
            session_secret=settings.auth_secret_key,
            session_ttl_seconds=settings.auth_session_ttl_seconds,
        )
    except OSError as exc:
        LOGGER.exception("Workspace directory initialization error: %s", exc)
        st.error(
            "Could not prepare local workspace directories (`data/`, `assets/`). "
            "Please check folder permissions and try again."
        )
        return
    except DatabaseError as exc:
        LOGGER.exception("Workspace SQLite initialization error: %s", exc)
        st.error(
            "Could not initialize the local SQLite workspace database. "
            "Please check file permissions and try again."
        )
        return
    except Exception as exc:  # pragma: no cover - defensive service guard
        LOGGER.exception("Workspace initialization failed: %s", exc)
        st.error("Workspace initialization failed. Please check the terminal logs.")
        return

    raw_session_token = st.session_state.get(AUTH_SESSION_TOKEN_KEY)
    active_session = auth_service.validate_session(
        raw_session_token if isinstance(raw_session_token, str) else None
    )
    if active_session is None:
        if raw_session_token:
            st.session_state[AUTH_NOTICE_KEY] = (
                "Your session expired or could not be verified. Please sign in again."
            )
            clear_user_workspace_session_state(preserve_notice=True)
        render_unauthenticated_sidebar(settings.app_name, settings.app_env)
        render_header(settings.app_name)
        st.divider()
        render_auth_page(auth_service, workspace_service=workspace_service)
        return

    def _logout_active_user() -> None:
        token = st.session_state.get(AUTH_SESSION_TOKEN_KEY)
        auth_service.logout(token if isinstance(token, str) else None)
        clear_user_workspace_session_state()

    try:
        user_workspace = workspace_service.ensure_user_workspace(
            active_session.user.id,
            display_name=active_session.user.display_name,
        )
        status = workspace_service.get_status(
            user_id=active_session.user.id,
            username=active_session.user.username,
            display_name=active_session.user.display_name,
            workspace_id=user_workspace.id,
        )
        ai_service = AIService(settings)
        notes_service = NotesService(workspace_service.sqlite_manager)
        document_service = DocumentService(
            workspace_service.sqlite_manager,
            settings.data_dir / "documents",
            vector_store=workspace_service.vector_store,
        )
        pdf_service = PDFProcessingService(
            workspace_service.sqlite_manager,
            document_service,
        )
        chunker = TextChunker(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        embedding_service = EmbeddingService(model_name=settings.embedding_model)
        indexing_service = VectorIndexingService(
            workspace_service.sqlite_manager,
            workspace_service.vector_store,
            chunker,
            embedding_service,
        )
        rag_service = RAGService(
            workspace_service.sqlite_manager,
            workspace_service.vector_store,
            embedding_service,
            ai_service,
            default_top_k=settings.rag_top_k,
        )
        search_service = SemanticSearchService(
            workspace_service.sqlite_manager,
            workspace_service.vector_store,
            embedding_service,
            default_top_k=settings.search_top_k,
        )
        speech_service = SpeechService(settings)
        ai_tools_service = AIToolsService(ai_service)
        agent_service = AgentService(ai_service, ai_tools_service, search_service)
    except OSError as exc:
        LOGGER.exception("Workspace directory initialization error: %s", exc)
        st.error(
            "Could not prepare local workspace directories (`data/`, `assets/`). "
            "Please check folder permissions and try again."
        )
        return
    except DatabaseError as exc:
        LOGGER.exception("Workspace SQLite initialization error: %s", exc)
        st.error(
            "Could not initialize the local SQLite workspace database. "
            "Please check file permissions and try again."
        )
        return
    except Exception as exc:  # pragma: no cover - defensive service guard
        LOGGER.exception("Workspace initialization failed: %s", exc)
        st.error("Workspace initialization failed. Please check the terminal logs.")
        return

    selected_page = render_sidebar(
        settings.app_name,
        settings.app_env,
        username=active_session.user.username,
        display_name=active_session.user.display_name,
        on_logout=_logout_active_user,
    )
    record_page_visit(selected_page)
    render_header(settings.app_name)
    st.divider()

    try:
        if selected_page == "AI Chat":
            render_ai_chat_page(status, ai_service=ai_service)
        elif selected_page == "Notes":
            render_notes_page(status, notes_service=notes_service)
        elif selected_page == "My Documents":
            render_documents_page(
                status,
                document_service=document_service,
                pdf_service=pdf_service,
                indexing_service=indexing_service,
            )
        elif selected_page == "Ask My Documents":
            render_ask_documents_page(
                status,
                rag_service=rag_service,
                search_service=search_service,
                document_service=document_service,
            )
        elif selected_page == "Voice Assistant":
            render_voice_assistant_page(
                status,
                speech_service=speech_service,
                ai_service=ai_service,
                rag_service=rag_service,
                document_service=document_service,
            )
        elif selected_page == "AI Tools":
            render_ai_tools_page(
                status,
                tools_service=ai_tools_service,
                agent_service=agent_service,
            )
        else:
            renderer = PAGE_RENDERERS.get(selected_page)
            if renderer is None:
                st.warning(f"Unknown section '{selected_page}'. Showing Home instead.")
                renderer = render_home_page
            renderer(status)
    except Exception as exc:  # pragma: no cover - defensive page guard
        LOGGER.exception("Error rendering page '%s': %s", selected_page, exc)
        st.error(
            f"An unexpected error occurred while displaying '{selected_page}'. "
            "Try switching sections or restarting Streamlit."
        )


if __name__ == "__main__":
    main()
