"""Reusable Streamlit layout helpers and shared UI sections for NEXORA AI."""

from __future__ import annotations

import streamlit as st

from services.workspace_service import WorkspaceStatus


def render_header(app_name: str) -> None:
    """Render the shared NEXORA AI application header."""
    st.title(app_name)
    st.subheader("Your Personal AI Knowledge Workspace")


def render_page_intro(
    title: str,
    description: str,
    placeholder_note: str | None = None,
) -> None:
    """Render a consistent section header, description, and placeholder banner."""
    st.markdown(f"### {title}")
    st.write(description)
    if placeholder_note:
        st.info(placeholder_note)


def render_empty_state(
    title: str,
    message: str,
    next_step: str,
) -> None:
    """Render a clearly labeled empty-state card using native Streamlit containers."""
    with st.container(border=True):
        st.markdown(f"#### {title}")
        st.write(message)
        st.caption(f"Planned integration: {next_step}")


def render_summary_card(
    label: str,
    value: str,
    delta: str,
    caption: str,
) -> None:
    """Render a bordered summary metric card with honest placeholder context."""
    with st.container(border=True):
        st.metric(label=label, value=value, delta=delta, delta_color="off")
        st.caption(caption)


def render_overview() -> None:
    """Render a concise summary of the layered NEXORA AI architecture."""
    st.info(
        "Cycle 1–14 foundation active: Python environment, modular architecture, "
        "Streamlit dashboard navigation, scrypt authentication + HMAC sessions, "
        "user-isolated SQLite persistence & ChromaDB vectors, Notes & Document "
        "management, Gemini AI Chat, PDF text extraction, Semantic Search, RAG Q&A "
        "with verified citations, Gnani Prisma Voice Assistant, 6 Gemini Productivity "
        "Tools, and the Controlled AI Agent are running. "
        "OCR for scanned PDFs remains scheduled for upcoming cycles."
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        with st.container(border=True):
            st.markdown("#### UI Layer")
            st.write(
                "`app.py` and `components/` manage Streamlit pages and navigation "
                "without embedding business logic."
            )
    with col2:
        with st.container(border=True):
            st.markdown("#### Services & Data")
            st.write(
                "`services/` and `database/` stay pure Python so AI, RAG, and "
                "storage logic remain easy to test."
            )
    with col3:
        with st.container(border=True):
            st.markdown("#### Config & Utils")
            st.write(
                "`config/` safely loads `.env` variables, while `utils/` provides "
                "reusable standard-library helpers."
            )


def render_architecture_overview() -> None:
    """Render the modular directory responsibilities and future roadmap."""
    st.markdown("#### Project Directory Structure")
    st.markdown(
        """
- `app.py` — Main Streamlit entry point and page routing.
- `config/` — Centralized environment loading and `Settings` dataclass.
- `components/` — Reusable Streamlit UI sections, sidebar navigation, and page views.
- `services/` — Pure-Python business logic and future AI/RAG/speech placeholders.
- `database/` — Future SQLite and ChromaDB storage adapters.
- `utils/` — Reusable standard-library helper functions.
- `tests/` — Automated `unittest` and `AppTest` verification suite.
- `assets/` — Static assets directory for future UI media.
- `data/` — Local workspace data directory (contents excluded from Git).
        """
    )

    st.markdown("#### Planned Future Integrations (Scaffolded)")
    st.markdown(
        """
| Integration | Module Boundary | Status |
| :--- | :--- | :--- |
| Auth & Sessions | `services/auth_service.py` | Active (Cycle 14 `scrypt` + HMAC Session Validation) |
| SQLite | `database/sqlite_manager.py` | Active (Cycle 4–14 User-Isolated Storage) |
| ChromaDB | `database/vector_store.py` | Active User/Workspace Vector Isolation (Cycle 8–14) |
| Gemini LLM | `services/ai_service.py` | Active (Cycle 6, Cycle 9 RAG, Cycle 12 Tools) |
| AI Agent | `services/agent_service.py` | Active (Cycle 13 Controlled Tool Selection & Guards) |
| AI Tools | `services/ai_tools_service.py` | Active (Cycle 12 Productivity Suite) |
| RAG & Search | `services/rag_service.py`, `services/semantic_search_service.py` | Active (Cycle 9–10; `KnowledgeService` placeholder kept) |
| Gnani Voice | `services/speech_service.py` | Active (Cycle 11 REST STT `/stt/v3`) |
        """
    )


def render_environment_status(status: WorkspaceStatus) -> None:
    """Render safe, non-sensitive environment and storage diagnostics."""
    st.markdown("#### Runtime & Configuration Status")
    st.write(
        {
            "app_name": status.app_name,
            "app_env": status.app_env,
            "app_port": status.app_port,
            "python_version": status.python_version,
            "data_dir": status.data_dir,
            "user_id": status.user_id,
            "username": status.username or "Not authenticated",
            "workspace_id": status.workspace_id,
            "workspace_name": status.workspace_name,
            "workspace_created_at": status.workspace_created_at,
            "auth_secret_key": "Configured" if status.auth_persistent_secret else "Ephemeral per-process",
            "gemini_api_key": "Configured" if status.gemini_configured else "Not configured",
            "gnani_api_key": "Configured" if status.gnani_configured else "Not configured",
        }
    )

    st.markdown("#### Storage Boundaries")
    st.write(
        {
            "sqlite": status.sqlite_status,
            "vector_store": status.vector_store_status,
        }
    )
