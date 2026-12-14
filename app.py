"""Main Streamlit entry point for NEXORA AI (Cycle 3 dashboard and navigation)."""

from __future__ import annotations

import streamlit as st

from components.layout import render_header
from components.navigation import record_page_visit, render_sidebar
from components.pages import PAGE_RENDERERS, render_home_page
from config.settings import get_settings
from database.sqlite_manager import DatabaseError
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
        workspace_service.initialize_workspace()
        status = workspace_service.get_status()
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

    selected_page = render_sidebar(settings.app_name, settings.app_env)
    record_page_visit(selected_page)
    render_header(settings.app_name)
    st.divider()

    renderer = PAGE_RENDERERS.get(selected_page)
    if renderer is None:
        st.warning(f"Unknown section '{selected_page}'. Showing Home instead.")
        renderer = render_home_page

    try:
        renderer(status)
    except Exception as exc:  # pragma: no cover - defensive page guard
        LOGGER.exception("Error rendering page '%s': %s", selected_page, exc)
        st.error(
            f"An unexpected error occurred while displaying '{selected_page}'. "
            "Try switching sections or restarting Streamlit."
        )


if __name__ == "__main__":
    main()
