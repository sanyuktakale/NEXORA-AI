"""Reusable Streamlit page layout sections for NEXORA AI."""

from __future__ import annotations

import streamlit as st

from services.workspace_service import WorkspaceStatus


def render_header(app_name: str) -> None:
    """Render the shared NEXORA AI application header."""
    st.title(app_name)
    st.subheader("Your Personal AI Knowledge Workspace")


def render_overview() -> None:
    """Render the main Cycle 2 workspace overview."""
    st.info(
        "Cycle 1 & Cycle 2 foundation active: Python environment, Streamlit UI, "
        "and modular project architecture are running. AI, RAG, and database "
        "features will be added in upcoming cycles."
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("### UI Layer")
        st.write(
            "`app.py` and `components/` manage Streamlit pages and navigation "
            "without embedding business logic."
        )
    with col2:
        st.markdown("### Services & Data")
        st.write(
            "`services/` and `database/` stay pure Python so AI, RAG, and "
            "storage logic remain easy to test."
        )
    with col3:
        st.markdown("### Config & Utils")
        st.write(
            "`config/` safely loads `.env` variables, while `utils/` provides "
            "reusable standard-library helpers."
        )


def render_architecture_overview() -> None:
    """Render the modular directory responsibilities and future roadmap."""
    st.markdown("### Project Directory Structure")
    st.markdown(
        """
- `app.py` — Main Streamlit entry point and page routing.
- `config/` — Centralized environment loading and `Settings` dataclass.
- `components/` — Reusable Streamlit UI sections and sidebar navigation.
- `services/` — Pure-Python business logic and future AI/RAG/speech placeholders.
- `database/` — Future SQLite and ChromaDB storage adapters.
- `utils/` — Reusable standard-library helper functions.
- `tests/` — Automated `unittest` and `AppTest` verification suite.
- `assets/` — Static assets directory for future UI media.
- `data/` — Local workspace data directory (contents excluded from Git).
        """
    )

    st.markdown("### Planned Future Integrations (Scaffolded)")
    st.markdown(
        """
| Integration | Module Boundary | Status |
| :--- | :--- | :--- |
| SQLite | `database/sqlite_manager.py` | Placeholder |
| ChromaDB | `database/vector_store.py` | Placeholder |
| Gemini LLM | `services/ai_service.py` | Placeholder |
| RAG Pipeline | `services/knowledge_service.py` | Placeholder |
| Gnani Voice | `services/speech_service.py` | Placeholder |
        """
    )


def render_environment_status(status: WorkspaceStatus) -> None:
    """Render safe, non-sensitive environment and storage diagnostics."""
    st.markdown("### Runtime & Configuration Status")
    st.write(
        {
            "app_name": status.app_name,
            "app_env": status.app_env,
            "app_port": status.app_port,
            "python_version": status.python_version,
            "data_dir": status.data_dir,
            "gemini_api_key": "Configured" if status.gemini_configured else "Not configured",
            "gnani_api_key": "Configured" if status.gnani_configured else "Not configured",
        }
    )

    st.markdown("### Planned Storage Boundaries")
    st.write(
        {
            "sqlite": status.sqlite_status,
            "vector_store": status.vector_store_status,
        }
    )
