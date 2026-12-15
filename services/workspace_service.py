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
    user_id: int | None = None
    username: str = ""
    user_display_name: str = ""
    auth_persistent_secret: bool = False
    legacy_unclaimed_count: int = 0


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

    def initialize_storage(self) -> None:
        """Prepare local directories and initialize SQLite tables and migrations."""
        self.ensure_local_directories()
        self.sqlite_manager.initialize_database()

    def ensure_user_workspace(
        self, user_id: int, *, display_name: str = ""
    ) -> WorkspaceRecord:
        """Initialize storage and return the authenticated user's isolated workspace."""
        self.initialize_storage()
        workspace_name = (
            f"{display_name.strip()}'s Workspace"
            if display_name and display_name.strip()
            else DEFAULT_WORKSPACE_NAME
        )
        return self.sqlite_manager.ensure_user_workspace(
            user_id,
            name=workspace_name,
        )

    def initialize_workspace(self) -> WorkspaceRecord:
        """Prepare local directories, initialize SQLite, and ensure default workspace."""
        self.initialize_storage()
        return self.sqlite_manager.ensure_default_workspace(
            name=DEFAULT_WORKSPACE_NAME,
            workspace_key=DEFAULT_WORKSPACE_KEY,
        )

    def get_active_workspace(
        self, *, user_id: int | None = None
    ) -> WorkspaceRecord | None:
        """Return the persisted workspace for `user_id` (or default unowned workspace)."""
        if not self.settings.sqlite_db_path.exists():
            return None
        if user_id is not None:
            return self.sqlite_manager.get_workspace_by_key(
                f"user_{int(user_id)}", user_id=user_id
            )
        return self.sqlite_manager.get_workspace_by_key(DEFAULT_WORKSPACE_KEY)

    def get_status(
        self,
        *,
        user_id: int | None = None,
        username: str = "",
        display_name: str = "",
        workspace_id: int | None = None,
    ) -> WorkspaceStatus:
        """Build a safe status snapshot scoped to `user_id` when authenticated."""
        workspace: WorkspaceRecord | None = None
        counts = {"documents": 0, "notes": 0}
        legacy_total = 0
        sqlite_status = self.sqlite_manager.describe()

        if self.settings.sqlite_db_path.exists():
            try:
                if user_id is not None:
                    if workspace_id is not None:
                        workspace = self.sqlite_manager.get_workspace_by_id(
                            workspace_id, user_id=user_id
                        )
                    else:
                        workspace = self.sqlite_manager.get_workspace_by_key(
                            f"user_{int(user_id)}", user_id=user_id
                        )
                    if workspace is not None:
                        counts = self.sqlite_manager.get_workspace_counts(
                            workspace.id, user_id=user_id
                        )
                else:
                    workspace = self.sqlite_manager.get_workspace_by_key(
                        DEFAULT_WORKSPACE_KEY
                    )
                    if workspace is not None and workspace.user_id is None:
                        counts = self.sqlite_manager.get_workspace_counts(workspace.id)
                legacy_counts = self.sqlite_manager.count_unclaimed_legacy_records()
                legacy_total = legacy_counts.get("notes", 0) + legacy_counts.get("documents", 0)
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
            user_id=user_id,
            username=username,
            user_display_name=display_name,
            auth_persistent_secret=self.settings.has_auth_secret,
            legacy_unclaimed_count=legacy_total,
        )
