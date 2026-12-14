"""SQLite database connection management, schema initialization, and workspace persistence."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import sqlite3

from utils.helpers import ensure_directory, get_logger

LOGGER = get_logger("nexora.database.sqlite")

DEFAULT_WORKSPACE_KEY = "default"
DEFAULT_WORKSPACE_NAME = "NEXORA Personal Workspace"

_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS workspaces (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        workspace_key TEXT NOT NULL UNIQUE,
        name TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS notes (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        workspace_id INTEGER NOT NULL,
        title TEXT NOT NULL,
        content TEXT NOT NULL DEFAULT '',
        tags TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        FOREIGN KEY (workspace_id) REFERENCES workspaces(id) ON DELETE CASCADE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS documents (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        workspace_id INTEGER NOT NULL,
        filename TEXT NOT NULL,
        file_type TEXT NOT NULL,
        file_path TEXT NOT NULL,
        file_size_bytes INTEGER NOT NULL DEFAULT 0,
        status TEXT NOT NULL DEFAULT 'pending',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        FOREIGN KEY (workspace_id) REFERENCES workspaces(id) ON DELETE CASCADE
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_notes_workspace_id
    ON notes(workspace_id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_documents_workspace_id
    ON documents(workspace_id)
    """,
)


class DatabaseError(Exception):
    """Raised when a SQLite connection, schema, or query operation fails."""


@dataclass(frozen=True)
class WorkspaceRecord:
    """Persisted workspace metadata loaded from SQLite."""

    id: int
    workspace_key: str
    name: str
    created_at: str
    updated_at: str


def _utc_now_iso() -> str:
    """Return a consistent UTC ISO-8601 timestamp string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _row_to_workspace(row: sqlite3.Row) -> WorkspaceRecord:
    """Convert a SQLite row into a typed `WorkspaceRecord`."""
    return WorkspaceRecord(
        id=int(row["id"]),
        workspace_key=str(row["workspace_key"]),
        name=str(row["name"]),
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
    )


class SQLiteManager:
    """Manages local SQLite connections, schema setup, and workspace records."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    @contextmanager
    def get_connection(self) -> Iterator[sqlite3.Connection]:
        """Yield a managed SQLite connection with commit/rollback and cleanup."""
        conn: sqlite3.Connection | None = None
        try:
            ensure_directory(self.db_path.parent)
            conn = sqlite3.connect(self.db_path, timeout=10.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA journal_mode = WAL;")
            yield conn
            conn.commit()
        except DatabaseError:
            if conn is not None:
                conn.rollback()
            raise
        except (sqlite3.Error, OSError) as exc:
            if conn is not None:
                conn.rollback()
            LOGGER.exception("SQLite operation failed for '%s': %s", self.db_path, exc)
            raise DatabaseError(f"Database operation failed: {exc}") from exc
        except Exception:
            if conn is not None:
                conn.rollback()
            raise
        finally:
            if conn is not None:
                conn.close()

    def initialize_database(self) -> None:
        """Create required tables and indexes if they do not already exist."""
        with self.get_connection() as conn:
            for statement in _SCHEMA_STATEMENTS:
                conn.execute(statement)

    def get_table_names(self) -> list[str]:
        """Return user-created table names in the SQLite database."""
        with self.get_connection() as conn:
            cursor = conn.execute(
                """
                SELECT name
                FROM sqlite_master
                WHERE type = ? AND name NOT LIKE ?
                ORDER BY name ASC
                """,
                ("table", "sqlite_%"),
            )
            return [str(row["name"]) for row in cursor.fetchall()]

    def ensure_default_workspace(
        self,
        name: str = DEFAULT_WORKSPACE_NAME,
        workspace_key: str = DEFAULT_WORKSPACE_KEY,
    ) -> WorkspaceRecord:
        """Create the default workspace once and return the persisted record."""
        clean_key = workspace_key.strip()
        clean_name = name.strip()
        if not clean_key or not clean_name:
            raise DatabaseError("Workspace key and name must not be empty.")

        now = _utc_now_iso()
        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO workspaces (workspace_key, name, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                """,
                (clean_key, clean_name, now, now),
            )
            row = conn.execute(
                """
                SELECT id, workspace_key, name, created_at, updated_at
                FROM workspaces
                WHERE workspace_key = ?
                """,
                (clean_key,),
            ).fetchone()

        if row is None:
            raise DatabaseError(f"Failed to retrieve workspace '{clean_key}'.")
        return _row_to_workspace(row)

    def create_workspace(self, name: str, workspace_key: str) -> WorkspaceRecord:
        """Insert a new workspace record and return it."""
        clean_key = workspace_key.strip()
        clean_name = name.strip()
        if not clean_key or not clean_name:
            raise DatabaseError("Workspace key and name must not be empty.")

        now = _utc_now_iso()
        with self.get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO workspaces (workspace_key, name, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                """,
                (clean_key, clean_name, now, now),
            )
            workspace_id = cursor.lastrowid
            row = conn.execute(
                """
                SELECT id, workspace_key, name, created_at, updated_at
                FROM workspaces
                WHERE id = ?
                """,
                (workspace_id,),
            ).fetchone()

        if row is None:
            raise DatabaseError("Failed to load newly created workspace.")
        return _row_to_workspace(row)

    def get_workspace_by_key(self, workspace_key: str) -> WorkspaceRecord | None:
        """Fetch a workspace by its unique `workspace_key`, or None if missing."""
        with self.get_connection() as conn:
            row = conn.execute(
                """
                SELECT id, workspace_key, name, created_at, updated_at
                FROM workspaces
                WHERE workspace_key = ?
                """,
                (workspace_key.strip(),),
            ).fetchone()
        return _row_to_workspace(row) if row is not None else None

    def get_workspace_by_id(self, workspace_id: int) -> WorkspaceRecord | None:
        """Fetch a workspace by its integer primary key `id`, or None if missing."""
        with self.get_connection() as conn:
            row = conn.execute(
                """
                SELECT id, workspace_key, name, created_at, updated_at
                FROM workspaces
                WHERE id = ?
                """,
                (workspace_id,),
            ).fetchone()
        return _row_to_workspace(row) if row is not None else None

    def list_workspaces(self) -> list[WorkspaceRecord]:
        """Return all persisted workspaces ordered by ID."""
        with self.get_connection() as conn:
            rows = conn.execute(
                """
                SELECT id, workspace_key, name, created_at, updated_at
                FROM workspaces
                ORDER BY id ASC
                """
            ).fetchall()
        return [_row_to_workspace(row) for row in rows]

    def get_workspace_counts(self, workspace_id: int) -> dict[str, int]:
        """Return persisted note and document counts for a workspace."""
        with self.get_connection() as conn:
            notes_row = conn.execute(
                "SELECT COUNT(*) AS total FROM notes WHERE workspace_id = ?",
                (workspace_id,),
            ).fetchone()
            docs_row = conn.execute(
                "SELECT COUNT(*) AS total FROM documents WHERE workspace_id = ?",
                (workspace_id,),
            ).fetchone()

        return {
            "notes": int(notes_row["total"]) if notes_row is not None else 0,
            "documents": int(docs_row["total"]) if docs_row is not None else 0,
        }

    def describe(self) -> dict[str, str | bool]:
        """Return safe metadata about the local SQLite database file."""
        exists = self.db_path.exists()
        return {
            "backend": "SQLite",
            "status": "Connected (Cycle 4 active)" if exists else "Ready (uninitialized)",
            "path": str(self.db_path),
            "exists": exists,
        }
