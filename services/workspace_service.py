"""Workspace status and initialization service (pure Python, UI-agnostic)."""

from __future__ import annotations

from dataclasses import dataclass
import platform

from config.settings import Settings
from database.sqlite_manager import (
    DEFAULT_WORKSPACE_KEY,
    DEFAULT_WORKSPACE_NAME,
    DatabaseError,
    SQLiteManager,
    WorkspaceRecord,
)
from database.vector_store import VectorStoreManager
from utils.helpers import ensure_directory


@dataclass(frozen=True)
class WorkspaceStatus:
    """Read-only summary of application configuration, workspace, and services."""

    app_name: str
    app_env: str
    app_port: int
    python_version: str
    data_dir: str
    sqlite_status: dict[str, str | bool]
    vector_store_status: dict[str, str | bool]
    gemini_configured: bool
    gnani_configured: bool
    workspace_id: int | None = None
    workspace_name: str = DEFAULT_WORKSPACE_NAME
    workspace_created_at: str = "Not initialized"
    document_count: int = 0
    note_count: int = 0


class WorkspaceService:
    """Coordinates non-UI workspace initialization, SQLite persistence, and status."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.sqlite_manager = SQLiteManager(settings.sqlite_db_path)
        self.vector_store = VectorStoreManager(settings.chroma_db_path)

    def ensure_local_directories(self) -> None:
        """Ensure local working directories exist before storage setup."""
        ensure_directory(self.settings.data_dir)
        ensure_directory(self.settings.data_dir / "documents")
        ensure_directory(self.settings.assets_dir)

    def initialize_workspace(self) -> WorkspaceRecord:
        """Prepare local directories, initialize SQLite, and ensure default workspace."""
        self.ensure_local_directories()
        self.sqlite_manager.initialize_database()
        return self.sqlite_manager.ensure_default_workspace(
            name=DEFAULT_WORKSPACE_NAME,
            workspace_key=DEFAULT_WORKSPACE_KEY,
        )

    def get_active_workspace(self) -> WorkspaceRecord | None:
        """Return the persisted default workspace if the database is initialized."""
        if not self.settings.sqlite_db_path.exists():
            return None
        return self.sqlite_manager.get_workspace_by_key(DEFAULT_WORKSPACE_KEY)

    def get_status(self) -> WorkspaceStatus:
        """Build a safe status snapshot including persisted SQLite workspace metadata."""
        workspace: WorkspaceRecord | None = None
        counts = {"documents": 0, "notes": 0}
        sqlite_status = self.sqlite_manager.describe()

        if self.settings.sqlite_db_path.exists():
            try:
                workspace = self.sqlite_manager.get_workspace_by_key(
                    DEFAULT_WORKSPACE_KEY
                )
                if workspace is not None:
                    counts = self.sqlite_manager.get_workspace_counts(workspace.id)
            except DatabaseError as exc:
                sqlite_status = {
                    **sqlite_status,
                    "status": f"Error ({exc})",
                }

        return WorkspaceStatus(
            app_name=self.settings.app_name,
            app_env=self.settings.app_env,
            app_port=self.settings.app_port,
            python_version=platform.python_version(),
            data_dir=str(self.settings.data_dir),
            sqlite_status=sqlite_status,
            vector_store_status=self.vector_store.describe(),
            gemini_configured=self.settings.has_gemini_key,
            gnani_configured=self.settings.has_gnani_key,
            workspace_id=workspace.id if workspace is not None else None,
            workspace_name=(
                workspace.name if workspace is not None else DEFAULT_WORKSPACE_NAME
            ),
            workspace_created_at=(
                workspace.created_at if workspace is not None else "Not initialized"
            ),
            document_count=counts["documents"],
            note_count=counts["notes"],
        )
