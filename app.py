"""Main Streamlit entry point for NEXORA AI (Cycle 2 modular architecture)."""

from __future__ import annotations

import streamlit as st

from components.layout import (
    render_architecture_overview,
    render_environment_status,
    render_header,
    render_overview,
)
from components.navigation import render_sidebar
from config.settings import get_settings
from services.workspace_service import WorkspaceService


def main() -> None:
    """Initialize configuration, workspace services, and Streamlit layout."""
    settings = get_settings()

    # `st.set_page_config` must be the first Streamlit call in the script.
    st.set_page_config(
        page_title=settings.app_name,
        layout="centered",
    )

    workspace_service = WorkspaceService(settings)
    workspace_service.ensure_local_directories()
    status = workspace_service.get_status()

    selected_page = render_sidebar(settings.app_name, settings.app_env)
    render_header(settings.app_name)

    if selected_page == "Overview":
        render_overview()
    elif selected_page == "Architecture":
        render_architecture_overview()
    else:
        render_environment_status(status)


if __name__ == "__main__":
    main()
