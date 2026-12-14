"""Workspace status and initialization service (pure Python, UI-agnostic)."""

from __future__ import annotations

from dataclasses import dataclass
import platform

from config.settings import Settings
from database.sqlite_manager import SQLiteManager
from database.vector_store import VectorStoreManager
from utils.helpers import ensure_directory


@dataclass(frozen=True)
class WorkspaceStatus:
    """Read-only summary of application configuration and planned services."""

    app_name: str
    app_env: str
    app_port: int
    python_version: str
    data_dir: str
    sqlite_status: dict[str, str | bool]
    vector_store_status: dict[str, str | bool]
    gemini_configured: bool
    gnani_configured: bool


class WorkspaceService:
    """Coordinates non-UI workspace checks and local directory preparation."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.sqlite_manager = SQLiteManager(settings.sqlite_db_path)
        self.vector_store = VectorStoreManager(settings.chroma_db_path)

    def ensure_local_directories(self) -> None:
        """Ensure local working directories exist without creating DB files."""
        ensure_directory(self.settings.data_dir)
        ensure_directory(self.settings.assets_dir)

    def get_status(self) -> WorkspaceStatus:
        """Build a safe status snapshot for UI display and diagnostics."""
        return WorkspaceStatus(
            app_name=self.settings.app_name,
            app_env=self.settings.app_env,
            app_port=self.settings.app_port,
            python_version=platform.python_version(),
            data_dir=str(self.settings.data_dir),
            sqlite_status=self.sqlite_manager.describe(),
            vector_store_status=self.vector_store.describe(),
            gemini_configured=self.settings.has_gemini_key,
            gnani_configured=self.settings.has_gnani_key,
        )
