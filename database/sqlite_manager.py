"""SQLite database connection management, schema initialization, auth & user isolation."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import sqlite3

from utils.helpers import ensure_directory, get_logger

LOGGER = get_logger("nexora.database.sqlite")

DEFAULT_WORKSPACE_KEY = "default"
DEFAULT_WORKSPACE_NAME = "NEXORA Personal Workspace"

_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT NOT NULL UNIQUE,
        email TEXT NOT NULL UNIQUE,
        display_name TEXT NOT NULL,
        password_hash TEXT NOT NULL,
        is_active INTEGER NOT NULL DEFAULT 1,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        last_login_at TEXT NOT NULL DEFAULT ''
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS user_sessions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        session_digest TEXT NOT NULL UNIQUE,
        expires_at TEXT NOT NULL,
        created_at TEXT NOT NULL,
        last_seen_at TEXT NOT NULL,
        revoked INTEGER NOT NULL DEFAULT 0,
        FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS workspaces (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        workspace_key TEXT NOT NULL UNIQUE,
        name TEXT NOT NULL,
        user_id INTEGER,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS notes (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        workspace_id INTEGER NOT NULL,
        user_id INTEGER,
        title TEXT NOT NULL,
        content TEXT NOT NULL DEFAULT '',
        tags TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        FOREIGN KEY (workspace_id) REFERENCES workspaces(id) ON DELETE CASCADE,
        FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS documents (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        document_uid TEXT NOT NULL UNIQUE,
        workspace_id INTEGER NOT NULL,
        user_id INTEGER,
        filename TEXT NOT NULL,
        file_type TEXT NOT NULL,
        file_path TEXT NOT NULL,
        file_size_bytes INTEGER NOT NULL DEFAULT 0,
        status TEXT NOT NULL DEFAULT 'uploaded',
        processed_hash TEXT NOT NULL DEFAULT '',
        page_count INTEGER NOT NULL DEFAULT 0,
        extracted_char_count INTEGER NOT NULL DEFAULT 0,
        processing_error TEXT NOT NULL DEFAULT '',
        processed_at TEXT NOT NULL DEFAULT '',
        vector_status TEXT NOT NULL DEFAULT 'not_indexed',
        vector_chunk_count INTEGER NOT NULL DEFAULT 0,
        indexed_hash TEXT NOT NULL DEFAULT '',
        embedding_model TEXT NOT NULL DEFAULT '',
        indexing_error TEXT NOT NULL DEFAULT '',
        indexed_at TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        FOREIGN KEY (workspace_id) REFERENCES workspaces(id) ON DELETE CASCADE,
        FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS document_pages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        document_id INTEGER NOT NULL,
        document_uid TEXT NOT NULL,
        workspace_id INTEGER NOT NULL,
        user_id INTEGER,
        page_number INTEGER NOT NULL,
        text_content TEXT NOT NULL DEFAULT '',
        char_count INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL,
        FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE,
        FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
        UNIQUE (document_id, page_number)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_user_sessions_user_id
    ON user_sessions(user_id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_notes_workspace_id
    ON notes(workspace_id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_documents_workspace_id
    ON documents(workspace_id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_document_pages_document_id
    ON document_pages(document_id)
    """,
)


class DatabaseError(Exception):
    """Raised when a SQLite connection, schema, or query operation fails."""


@dataclass(frozen=True)
class UserRecord:
    """Persisted NEXORA user identity (hash-only password storage)."""

    id: int
    username: str
    email: str
    display_name: str
    password_hash: str = field(repr=False)
    is_active: bool
    created_at: str
    updated_at: str
    last_login_at: str = ""


@dataclass(frozen=True)
class SessionRecord:
    """Persisted server-side session entry identified by HMAC digest."""

    id: int
    user_id: int
    session_digest: str = field(repr=False)
    expires_at: str
    created_at: str
    last_seen_at: str
    revoked: bool = False


@dataclass(frozen=True)
class WorkspaceRecord:
    """Persisted workspace metadata loaded from SQLite."""

    id: int
    workspace_key: str
    name: str
    created_at: str
    updated_at: str
    user_id: int | None = None


@dataclass(frozen=True)
class NoteRecord:
    """Persisted personal note loaded from SQLite."""

    id: int
    workspace_id: int
    title: str
    content: str
    tags: str
    created_at: str
    updated_at: str
    user_id: int | None = None


@dataclass(frozen=True)
class DocumentRecord:
    """Persisted uploaded document metadata loaded from SQLite."""

    id: int
    document_uid: str
    workspace_id: int
    filename: str
    file_type: str
    file_path: str
    file_size_bytes: int
    status: str
    created_at: str
    updated_at: str
    processed_hash: str = ""
    page_count: int = 0
    extracted_char_count: int = 0
    processing_error: str = ""
    processed_at: str = ""
    vector_status: str = "not_indexed"
    vector_chunk_count: int = 0
    indexed_hash: str = ""
    embedding_model: str = ""
    indexing_error: str = ""
    indexed_at: str = ""
    user_id: int | None = None


@dataclass(frozen=True)
class DocumentPageRecord:
    """Persisted extracted text for a single PDF page."""

    id: int
    document_id: int
    document_uid: str
    workspace_id: int
    page_number: int
    text_content: str
    char_count: int
    created_at: str
    user_id: int | None = None


def _utc_now_iso() -> str:
    """Return a consistent UTC ISO-8601 timestamp string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _row_to_user(row: sqlite3.Row) -> UserRecord:
    """Convert a SQLite row into a typed `UserRecord`."""
    return UserRecord(
        id=int(row["id"]),
        username=str(row["username"]),
        email=str(row["email"]),
        display_name=str(row["display_name"]),
        password_hash=str(row["password_hash"]),
        is_active=bool(row["is_active"]),
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
        last_login_at=str(row["last_login_at"]),
    )


def _row_to_session(row: sqlite3.Row) -> SessionRecord:
    """Convert a SQLite row into a typed `SessionRecord`."""
    return SessionRecord(
        id=int(row["id"]),
        user_id=int(row["user_id"]),
        session_digest=str(row["session_digest"]),
        expires_at=str(row["expires_at"]),
        created_at=str(row["created_at"]),
        last_seen_at=str(row["last_seen_at"]),
        revoked=bool(row["revoked"]),
    )


def _row_to_workspace(row: sqlite3.Row) -> WorkspaceRecord:
    """Convert a SQLite row into a typed `WorkspaceRecord`."""
    raw_uid = row["user_id"] if "user_id" in row.keys() else None
    return WorkspaceRecord(
        id=int(row["id"]),
        workspace_key=str(row["workspace_key"]),
        name=str(row["name"]),
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
        user_id=int(raw_uid) if raw_uid is not None else None,
    )


def _row_to_note(row: sqlite3.Row) -> NoteRecord:
    """Convert a SQLite row into a typed `NoteRecord`."""
    raw_uid = row["user_id"] if "user_id" in row.keys() else None
    return NoteRecord(
        id=int(row["id"]),
        workspace_id=int(row["workspace_id"]),
        title=str(row["title"]),
        content=str(row["content"]),
        tags=str(row["tags"]),
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
        user_id=int(raw_uid) if raw_uid is not None else None,
    )


def _row_to_document(row: sqlite3.Row) -> DocumentRecord:
    """Convert a SQLite row into a typed `DocumentRecord`."""
    raw_uid = row["user_id"] if "user_id" in row.keys() else None
    return DocumentRecord(
        id=int(row["id"]),
        document_uid=str(row["document_uid"]),
        workspace_id=int(row["workspace_id"]),
        filename=str(row["filename"]),
        file_type=str(row["file_type"]),
        file_path=str(row["file_path"]),
        file_size_bytes=int(row["file_size_bytes"]),
        status=str(row["status"]),
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
        processed_hash=str(row["processed_hash"]),
        page_count=int(row["page_count"]),
        extracted_char_count=int(row["extracted_char_count"]),
        processing_error=str(row["processing_error"]),
        processed_at=str(row["processed_at"]),
        vector_status=str(row["vector_status"]),
        vector_chunk_count=int(row["vector_chunk_count"]),
        indexed_hash=str(row["indexed_hash"]),
        embedding_model=str(row["embedding_model"]),
        indexing_error=str(row["indexing_error"]),
        indexed_at=str(row["indexed_at"]),
        user_id=int(raw_uid) if raw_uid is not None else None,
    )


def _row_to_document_page(row: sqlite3.Row) -> DocumentPageRecord:
    """Convert a SQLite row into a typed `DocumentPageRecord`."""
    raw_uid = row["user_id"] if "user_id" in row.keys() else None
    return DocumentPageRecord(
        id=int(row["id"]),
        document_id=int(row["document_id"]),
        document_uid=str(row["document_uid"]),
        workspace_id=int(row["workspace_id"]),
        page_number=int(row["page_number"]),
        text_content=str(row["text_content"]),
        char_count=int(row["char_count"]),
        created_at=str(row["created_at"]),
        user_id=int(raw_uid) if raw_uid is not None else None,
    )


class SQLiteManager:
    """Manages local SQLite connections, schema setup, auth, and user-isolated records."""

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
        """Create required tables, run safe migrations, and ensure indexes."""
        with self.get_connection() as conn:
            for statement in _SCHEMA_STATEMENTS:
                conn.execute(statement)
            self._migrate_documents_table(conn)
            self._migrate_user_isolation_columns(conn)

    def _migrate_documents_table(self, conn: sqlite3.Connection) -> None:
        """Non-destructively add Cycle 5/7/8 columns to pre-existing databases."""
        cols = conn.execute("PRAGMA table_info(documents)").fetchall()
        col_names = {str(row["name"]) for row in cols}
        if "document_uid" not in col_names:
            conn.execute(
                "ALTER TABLE documents ADD COLUMN document_uid TEXT NOT NULL DEFAULT ''"
            )
            conn.execute(
                """
                UPDATE documents
                SET document_uid = 'doc_legacy_' || id
                WHERE document_uid = ''
                """
            )
        migrations: tuple[tuple[str, str], ...] = (
            (
                "processed_hash",
                "ALTER TABLE documents ADD COLUMN processed_hash TEXT NOT NULL DEFAULT ''",
            ),
            (
                "page_count",
                "ALTER TABLE documents ADD COLUMN page_count INTEGER NOT NULL DEFAULT 0",
            ),
            (
                "extracted_char_count",
                "ALTER TABLE documents ADD COLUMN extracted_char_count INTEGER NOT NULL DEFAULT 0",
            ),
            (
                "processing_error",
                "ALTER TABLE documents ADD COLUMN processing_error TEXT NOT NULL DEFAULT ''",
            ),
            (
                "processed_at",
                "ALTER TABLE documents ADD COLUMN processed_at TEXT NOT NULL DEFAULT ''",
            ),
            (
                "vector_status",
                "ALTER TABLE documents ADD COLUMN vector_status TEXT NOT NULL DEFAULT 'not_indexed'",
            ),
            (
                "vector_chunk_count",
                "ALTER TABLE documents ADD COLUMN vector_chunk_count INTEGER NOT NULL DEFAULT 0",
            ),
            (
                "indexed_hash",
                "ALTER TABLE documents ADD COLUMN indexed_hash TEXT NOT NULL DEFAULT ''",
            ),
            (
                "embedding_model",
                "ALTER TABLE documents ADD COLUMN embedding_model TEXT NOT NULL DEFAULT ''",
            ),
            (
                "indexing_error",
                "ALTER TABLE documents ADD COLUMN indexing_error TEXT NOT NULL DEFAULT ''",
            ),
            (
                "indexed_at",
                "ALTER TABLE documents ADD COLUMN indexed_at TEXT NOT NULL DEFAULT ''",
            ),
        )
        for col_name, ddl in migrations:
            if col_name not in col_names:
                conn.execute(ddl)
        conn.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS idx_documents_document_uid
            ON documents(document_uid)
            """
        )

    def _migrate_user_isolation_columns(self, conn: sqlite3.Connection) -> None:
        """Non-destructively add nullable `user_id` columns for Cycle 14 isolation.

        Pre-authentication records keep `user_id IS NULL` (quarantined) and are
        never silently reassigned to an arbitrary registered user.
        """
        table_ddl: tuple[tuple[str, str, str], ...] = (
            (
                "workspaces",
                "PRAGMA table_info(workspaces)",
                "ALTER TABLE workspaces ADD COLUMN user_id INTEGER REFERENCES users(id) ON DELETE CASCADE",
            ),
            (
                "notes",
                "PRAGMA table_info(notes)",
                "ALTER TABLE notes ADD COLUMN user_id INTEGER REFERENCES users(id) ON DELETE CASCADE",
            ),
            (
                "documents",
                "PRAGMA table_info(documents)",
                "ALTER TABLE documents ADD COLUMN user_id INTEGER REFERENCES users(id) ON DELETE CASCADE",
            ),
            (
                "document_pages",
                "PRAGMA table_info(document_pages)",
                "ALTER TABLE document_pages ADD COLUMN user_id INTEGER REFERENCES users(id) ON DELETE CASCADE",
            ),
        )
        for _table_name, pragma_sql, alter_sql in table_ddl:
            cols = conn.execute(pragma_sql).fetchall()
            col_names = {str(row["name"]) for row in cols}
            if "user_id" not in col_names:
                conn.execute(alter_sql)
        for index_sql in (
            "CREATE INDEX IF NOT EXISTS idx_workspaces_user_id ON workspaces(user_id)",
            "CREATE INDEX IF NOT EXISTS idx_notes_user_id ON notes(user_id)",
            "CREATE INDEX IF NOT EXISTS idx_documents_user_id ON documents(user_id)",
            "CREATE INDEX IF NOT EXISTS idx_document_pages_user_id ON document_pages(user_id)",
        ):
            conn.execute(index_sql)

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

    def count_unclaimed_legacy_records(self) -> dict[str, int]:
        """Count pre-authentication records that remain quarantined (`user_id IS NULL`)."""
        queries: tuple[tuple[str, str], ...] = (
            ("workspaces", "SELECT COUNT(*) AS total FROM workspaces WHERE user_id IS NULL"),
            ("notes", "SELECT COUNT(*) AS total FROM notes WHERE user_id IS NULL"),
            ("documents", "SELECT COUNT(*) AS total FROM documents WHERE user_id IS NULL"),
            ("document_pages", "SELECT COUNT(*) AS total FROM document_pages WHERE user_id IS NULL"),
        )
        with self.get_connection() as conn:
            counts: dict[str, int] = {}
            for table_name, sql in queries:
                row = conn.execute(sql).fetchone()
                counts[table_name] = int(row["total"]) if row is not None else 0
            return counts

    # ------------------------------------------------------------------
    # User & Session persistence (Cycle 14)
    # ------------------------------------------------------------------

    def create_user(
        self,
        username: str,
        email: str,
        display_name: str,
        password_hash: str,
    ) -> UserRecord:
        """Persist a new user record (storing password hash only)."""
        now = _utc_now_iso()
        with self.get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO users (
                    username,
                    email,
                    display_name,
                    password_hash,
                    is_active,
                    created_at,
                    updated_at
                )
                VALUES (?, ?, ?, ?, 1, ?, ?)
                """,
                (username, email, display_name, password_hash, now, now),
            )
            user_id = cursor.lastrowid
            row = conn.execute(
                """
                SELECT id, username, email, display_name, password_hash,
                       is_active, created_at, updated_at, last_login_at
                FROM users
                WHERE id = ?
                """,
                (user_id,),
            ).fetchone()
        if row is None:
            raise DatabaseError("Failed to load newly created user.")
        return _row_to_user(row)

    def get_user_by_id(self, user_id: int) -> UserRecord | None:
        """Fetch a user by ID."""
        with self.get_connection() as conn:
            row = conn.execute(
                """
                SELECT id, username, email, display_name, password_hash,
                       is_active, created_at, updated_at, last_login_at
                FROM users
                WHERE id = ?
                """,
                (user_id,),
            ).fetchone()
        return _row_to_user(row) if row is not None else None

    def get_user_by_identifier(self, identifier: str) -> UserRecord | None:
        """Fetch a user matching canonical lowercase username or email."""
        clean = identifier.strip().lower()
        with self.get_connection() as conn:
            row = conn.execute(
                """
                SELECT id, username, email, display_name, password_hash,
                       is_active, created_at, updated_at, last_login_at
                FROM users
                WHERE username = ? OR email = ?
                """,
                (clean, clean),
            ).fetchone()
        return _row_to_user(row) if row is not None else None

    def update_user_last_login(self, user_id: int) -> None:
        """Record the timestamp of the user's latest login."""
        now = _utc_now_iso()
        with self.get_connection() as conn:
            conn.execute(
                """
                UPDATE users
                SET last_login_at = ?, updated_at = ?
                WHERE id = ?
                """,
                (now, now, user_id),
            )

    def create_user_session(
        self,
        user_id: int,
        session_digest: str,
        expires_at: str,
    ) -> SessionRecord:
        """Create a persisted server-side session keyed by HMAC digest."""
        now = _utc_now_iso()
        with self.get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO user_sessions (
                    user_id,
                    session_digest,
                    expires_at,
                    created_at,
                    last_seen_at,
                    revoked
                )
                VALUES (?, ?, ?, ?, ?, 0)
                """,
                (user_id, session_digest, expires_at, now, now),
            )
            session_id = cursor.lastrowid
            row = conn.execute(
                """
                SELECT id, user_id, session_digest, expires_at, created_at, last_seen_at, revoked
                FROM user_sessions
                WHERE id = ?
                """,
                (session_id,),
            ).fetchone()
        if row is None:
            raise DatabaseError("Failed to create user session.")
        return _row_to_session(row)

    def get_session_with_user(
        self, session_digest: str
    ) -> tuple[SessionRecord, UserRecord] | None:
        """Load a session row and its associated user record by `session_digest`."""
        with self.get_connection() as conn:
            row = conn.execute(
                """
                SELECT
                    s.id AS s_id,
                    s.user_id AS s_user_id,
                    s.session_digest AS s_digest,
                    s.expires_at AS s_expires_at,
                    s.created_at AS s_created_at,
                    s.last_seen_at AS s_last_seen_at,
                    s.revoked AS s_revoked,
                    u.id AS u_id,
                    u.username AS u_username,
                    u.email AS u_email,
                    u.display_name AS u_display_name,
                    u.password_hash AS u_password_hash,
                    u.is_active AS u_is_active,
                    u.created_at AS u_created_at,
                    u.updated_at AS u_updated_at,
                    u.last_login_at AS u_last_login_at
                FROM user_sessions AS s
                INNER JOIN users AS u ON u.id = s.user_id
                WHERE s.session_digest = ?
                """,
                (session_digest,),
            ).fetchone()
        if row is None:
            return None
        session = SessionRecord(
            id=int(row["s_id"]),
            user_id=int(row["s_user_id"]),
            session_digest=str(row["s_digest"]),
            expires_at=str(row["s_expires_at"]),
            created_at=str(row["s_created_at"]),
            last_seen_at=str(row["s_last_seen_at"]),
            revoked=bool(row["s_revoked"]),
        )
        user = UserRecord(
            id=int(row["u_id"]),
            username=str(row["u_username"]),
            email=str(row["u_email"]),
            display_name=str(row["u_display_name"]),
            password_hash=str(row["u_password_hash"]),
            is_active=bool(row["u_is_active"]),
            created_at=str(row["u_created_at"]),
            updated_at=str(row["u_updated_at"]),
            last_login_at=str(row["u_last_login_at"]),
        )
        return session, user

    def touch_session(self, session_id: int) -> None:
        """Update `last_seen_at` for an active validated session."""
        now = _utc_now_iso()
        with self.get_connection() as conn:
            conn.execute(
                "UPDATE user_sessions SET last_seen_at = ? WHERE id = ?",
                (now, session_id),
            )

    def revoke_session_by_digest(self, session_digest: str) -> bool:
        """Invalidate a session server-side so its token cannot be reused."""
        with self.get_connection() as conn:
            cursor = conn.execute(
                "UPDATE user_sessions SET revoked = 1 WHERE session_digest = ? AND revoked = 0",
                (session_digest,),
            )
            return cursor.rowcount > 0

    def revoke_all_user_sessions(self, user_id: int) -> int:
        """Revoke all active sessions belonging to `user_id`."""
        with self.get_connection() as conn:
            cursor = conn.execute(
                "UPDATE user_sessions SET revoked = 1 WHERE user_id = ? AND revoked = 0",
                (user_id,),
            )
            return int(cursor.rowcount)

    # ------------------------------------------------------------------
    # Workspace persistence & ownership guards
    # ------------------------------------------------------------------

    @staticmethod
    def _load_workspace_row(
        conn: sqlite3.Connection, workspace_id: int
    ) -> WorkspaceRecord | None:
        row = conn.execute(
            """
            SELECT id, workspace_key, name, user_id, created_at, updated_at
            FROM workspaces
            WHERE id = ?
            """,
            (workspace_id,),
        ).fetchone()
        return _row_to_workspace(row) if row is not None else None

    def _authorize_workspace(
        self,
        conn: sqlite3.Connection,
        workspace_id: int,
        user_id: int | None,
    ) -> WorkspaceRecord | None:
        """Return workspace if authorized for `user_id` (fail-closed on mismatch).

        - If `user_id` is supplied: `workspace.user_id` must match `user_id`
          (unclaimed legacy `NULL` workspaces and other users' workspaces are denied).
        - If `user_id` is None: user-owned workspaces (`workspace.user_id is not None`)
          are denied so unscoped callers cannot bypass ownership.
        """
        workspace = self._load_workspace_row(conn, workspace_id)
        if workspace is None:
            return None
        if user_id is not None:
            if workspace.user_id != user_id:
                return None
            return workspace
        if workspace.user_id is not None:
            return None
        return workspace

    def ensure_user_workspace(
        self,
        user_id: int,
        *,
        name: str | None = None,
    ) -> WorkspaceRecord:
        """Create or fetch the dedicated isolated workspace owned by `user_id`."""
        if user_id <= 0:
            raise DatabaseError("A valid user_id is required to initialize a user workspace.")
        clean_key = f"user_{int(user_id)}"
        clean_name = (name or "").strip() or DEFAULT_WORKSPACE_NAME
        now = _utc_now_iso()
        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO workspaces (workspace_key, name, user_id, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (clean_key, clean_name, user_id, now, now),
            )
            row = conn.execute(
                """
                SELECT id, workspace_key, name, user_id, created_at, updated_at
                FROM workspaces
                WHERE workspace_key = ? AND user_id = ?
                """,
                (clean_key, user_id),
            ).fetchone()
        if row is None:
            raise DatabaseError(f"Failed to retrieve workspace for user #{user_id}.")
        return _row_to_workspace(row)

    def ensure_default_workspace(
        self,
        name: str = DEFAULT_WORKSPACE_NAME,
        workspace_key: str = DEFAULT_WORKSPACE_KEY,
    ) -> WorkspaceRecord:
        """Create the legacy unowned default workspace once and return the record."""
        clean_key = workspace_key.strip()
        clean_name = name.strip()
        if not clean_key or not clean_name:
            raise DatabaseError("Workspace key and name must not be empty.")

        now = _utc_now_iso()
        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO workspaces (workspace_key, name, user_id, created_at, updated_at)
                VALUES (?, ?, NULL, ?, ?)
                """,
                (clean_key, clean_name, now, now),
            )
            row = conn.execute(
                """
                SELECT id, workspace_key, name, user_id, created_at, updated_at
                FROM workspaces
                WHERE workspace_key = ?
                """,
                (clean_key,),
            ).fetchone()

        if row is None:
            raise DatabaseError(f"Failed to retrieve workspace '{clean_key}'.")
        return _row_to_workspace(row)

    def create_workspace(
        self,
        name: str,
        workspace_key: str,
        *,
        user_id: int | None = None,
    ) -> WorkspaceRecord:
        """Insert a new workspace record (optionally owned by `user_id`) and return it."""
        clean_key = workspace_key.strip()
        clean_name = name.strip()
        if not clean_key or not clean_name:
            raise DatabaseError("Workspace key and name must not be empty.")

        now = _utc_now_iso()
        with self.get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO workspaces (workspace_key, name, user_id, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (clean_key, clean_name, user_id, now, now),
            )
            workspace_id = cursor.lastrowid
            row = conn.execute(
                """
                SELECT id, workspace_key, name, user_id, created_at, updated_at
                FROM workspaces
                WHERE id = ?
                """,
                (workspace_id,),
            ).fetchone()

        if row is None:
            raise DatabaseError("Failed to load newly created workspace.")
        return _row_to_workspace(row)

    def get_workspace_by_key(
        self, workspace_key: str, *, user_id: int | None = None
    ) -> WorkspaceRecord | None:
        """Fetch a workspace by `workspace_key` (enforcing `user_id` when supplied)."""
        with self.get_connection() as conn:
            if user_id is not None:
                row = conn.execute(
                    """
                    SELECT id, workspace_key, name, user_id, created_at, updated_at
                    FROM workspaces
                    WHERE workspace_key = ? AND user_id = ?
                    """,
                    (workspace_key.strip(), user_id),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT id, workspace_key, name, user_id, created_at, updated_at
                    FROM workspaces
                    WHERE workspace_key = ?
                    """,
                    (workspace_key.strip(),),
                ).fetchone()
        return _row_to_workspace(row) if row is not None else None

    def get_workspace_by_id(
        self, workspace_id: int, *, user_id: int | None = None
    ) -> WorkspaceRecord | None:
        """Fetch a workspace by primary key `id`, enforcing ownership when scoped."""
        with self.get_connection() as conn:
            if user_id is not None:
                row = conn.execute(
                    """
                    SELECT id, workspace_key, name, user_id, created_at, updated_at
                    FROM workspaces
                    WHERE id = ? AND user_id = ?
                    """,
                    (workspace_id, user_id),
                ).fetchone()
                return _row_to_workspace(row) if row is not None else None
            return self._load_workspace_row(conn, workspace_id)

    def list_workspaces(self, *, user_id: int | None = None) -> list[WorkspaceRecord]:
        """Return persisted workspaces ordered by ID (filtered when `user_id` is given)."""
        with self.get_connection() as conn:
            if user_id is not None:
                rows = conn.execute(
                    """
                    SELECT id, workspace_key, name, user_id, created_at, updated_at
                    FROM workspaces
                    WHERE user_id = ?
                    ORDER BY id ASC
                    """,
                    (user_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, workspace_key, name, user_id, created_at, updated_at
                    FROM workspaces
                    ORDER BY id ASC
                    """
                ).fetchall()
        return [_row_to_workspace(row) for row in rows]

    def get_workspace_counts(
        self, workspace_id: int, *, user_id: int | None = None
    ) -> dict[str, int]:
        """Return persisted note and document counts for an authorized workspace."""
        with self.get_connection() as conn:
            ws = self._authorize_workspace(conn, workspace_id, user_id)
            if ws is None:
                return {"notes": 0, "documents": 0}
            if user_id is not None:
                notes_row = conn.execute(
                    "SELECT COUNT(*) AS total FROM notes WHERE workspace_id = ? AND user_id = ?",
                    (workspace_id, user_id),
                ).fetchone()
                docs_row = conn.execute(
                    "SELECT COUNT(*) AS total FROM documents WHERE workspace_id = ? AND user_id = ?",
                    (workspace_id, user_id),
                ).fetchone()
            else:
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

    # ------------------------------------------------------------------
    # Notes CRUD (workspace + user ownership isolated)
    # ------------------------------------------------------------------

    def create_note(
        self,
        workspace_id: int,
        title: str,
        content: str,
        tags: str = "",
        *,
        user_id: int | None = None,
    ) -> NoteRecord:
        """Insert a new note into SQLite bound to the authorized owner and workspace."""
        now = _utc_now_iso()
        with self.get_connection() as conn:
            ws = self._authorize_workspace(conn, workspace_id, user_id)
            if ws is None:
                raise DatabaseError("Workspace access denied or workspace not found.")
            effective_user_id = ws.user_id if user_id is None else user_id
            cursor = conn.execute(
                """
                INSERT INTO notes (workspace_id, user_id, title, content, tags, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (workspace_id, effective_user_id, title, content, tags, now, now),
            )
            note_id = cursor.lastrowid
            row = conn.execute(
                """
                SELECT id, workspace_id, user_id, title, content, tags, created_at, updated_at
                FROM notes
                WHERE id = ? AND workspace_id = ?
                """,
                (note_id, workspace_id),
            ).fetchone()

        if row is None:
            raise DatabaseError("Failed to load newly created note.")
        return _row_to_note(row)

    def list_notes(
        self, workspace_id: int, *, user_id: int | None = None
    ) -> list[NoteRecord]:
        """Return notes in `workspace_id` enforcing user ownership when scoped."""
        with self.get_connection() as conn:
            ws = self._authorize_workspace(conn, workspace_id, user_id)
            if ws is None:
                return []
            if user_id is not None:
                rows = conn.execute(
                    """
                    SELECT id, workspace_id, user_id, title, content, tags, created_at, updated_at
                    FROM notes
                    WHERE workspace_id = ? AND user_id = ?
                    ORDER BY updated_at DESC, id DESC
                    """,
                    (workspace_id, user_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, workspace_id, user_id, title, content, tags, created_at, updated_at
                    FROM notes
                    WHERE workspace_id = ? AND user_id IS NULL
                    ORDER BY updated_at DESC, id DESC
                    """,
                    (workspace_id,),
                ).fetchall()
        return [_row_to_note(row) for row in rows]

    def get_note_by_id(
        self, workspace_id: int, note_id: int, *, user_id: int | None = None
    ) -> NoteRecord | None:
        """Fetch a single note scoped to `workspace_id` and `user_id`."""
        with self.get_connection() as conn:
            ws = self._authorize_workspace(conn, workspace_id, user_id)
            if ws is None:
                return None
            if user_id is not None:
                row = conn.execute(
                    """
                    SELECT id, workspace_id, user_id, title, content, tags, created_at, updated_at
                    FROM notes
                    WHERE id = ? AND workspace_id = ? AND user_id = ?
                    """,
                    (note_id, workspace_id, user_id),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT id, workspace_id, user_id, title, content, tags, created_at, updated_at
                    FROM notes
                    WHERE id = ? AND workspace_id = ? AND user_id IS NULL
                    """,
                    (note_id, workspace_id),
                ).fetchone()
        return _row_to_note(row) if row is not None else None

    def update_note(
        self,
        workspace_id: int,
        note_id: int,
        title: str,
        content: str,
        tags: str = "",
        *,
        user_id: int | None = None,
    ) -> NoteRecord | None:
        """Update an existing note only if owned by the active workspace and user."""
        now = _utc_now_iso()
        with self.get_connection() as conn:
            ws = self._authorize_workspace(conn, workspace_id, user_id)
            if ws is None:
                return None
            if user_id is not None:
                cursor = conn.execute(
                    """
                    UPDATE notes
                    SET title = ?, content = ?, tags = ?, updated_at = ?
                    WHERE id = ? AND workspace_id = ? AND user_id = ?
                    """,
                    (title, content, tags, now, note_id, workspace_id, user_id),
                )
                if cursor.rowcount == 0:
                    return None
                row = conn.execute(
                    """
                    SELECT id, workspace_id, user_id, title, content, tags, created_at, updated_at
                    FROM notes
                    WHERE id = ? AND workspace_id = ? AND user_id = ?
                    """,
                    (note_id, workspace_id, user_id),
                ).fetchone()
            else:
                cursor = conn.execute(
                    """
                    UPDATE notes
                    SET title = ?, content = ?, tags = ?, updated_at = ?
                    WHERE id = ? AND workspace_id = ? AND user_id IS NULL
                    """,
                    (title, content, tags, now, note_id, workspace_id),
                )
                if cursor.rowcount == 0:
                    return None
                row = conn.execute(
                    """
                    SELECT id, workspace_id, user_id, title, content, tags, created_at, updated_at
                    FROM notes
                    WHERE id = ? AND workspace_id = ? AND user_id IS NULL
                    """,
                    (note_id, workspace_id),
                ).fetchone()
        return _row_to_note(row) if row is not None else None

    def delete_note(
        self, workspace_id: int, note_id: int, *, user_id: int | None = None
    ) -> bool:
        """Delete a note only if owned by `workspace_id` and `user_id`."""
        with self.get_connection() as conn:
            ws = self._authorize_workspace(conn, workspace_id, user_id)
            if ws is None:
                return False
            if user_id is not None:
                cursor = conn.execute(
                    "DELETE FROM notes WHERE id = ? AND workspace_id = ? AND user_id = ?",
                    (note_id, workspace_id, user_id),
                )
            else:
                cursor = conn.execute(
                    "DELETE FROM notes WHERE id = ? AND workspace_id = ? AND user_id IS NULL",
                    (note_id, workspace_id),
                )
            return cursor.rowcount > 0

    # ------------------------------------------------------------------
    # Documents & Pages CRUD (workspace + user ownership isolated)
    # ------------------------------------------------------------------

    def create_document(
        self,
        workspace_id: int,
        document_uid: str,
        filename: str,
        file_type: str,
        file_path: str,
        file_size_bytes: int,
        status: str = "uploaded",
        *,
        user_id: int | None = None,
    ) -> DocumentRecord:
        """Insert document metadata bound to the authorized workspace and user."""
        now = _utc_now_iso()
        with self.get_connection() as conn:
            ws = self._authorize_workspace(conn, workspace_id, user_id)
            if ws is None:
                raise DatabaseError("Workspace access denied or workspace not found.")
            effective_user_id = ws.user_id if user_id is None else user_id
            cursor = conn.execute(
                """
                INSERT INTO documents (
                    document_uid,
                    workspace_id,
                    user_id,
                    filename,
                    file_type,
                    file_path,
                    file_size_bytes,
                    status,
                    created_at,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    document_uid,
                    workspace_id,
                    effective_user_id,
                    filename,
                    file_type,
                    file_path,
                    file_size_bytes,
                    status,
                    now,
                    now,
                ),
            )
            doc_id = cursor.lastrowid
            row = self._select_document_row_by_id(
                conn, workspace_id, int(doc_id or 0), user_id=effective_user_id
            )

        if row is None:
            raise DatabaseError("Failed to load newly created document metadata.")
        return _row_to_document(row)

    @staticmethod
    def _select_document_row_by_id(
        conn: sqlite3.Connection,
        workspace_id: int,
        document_id: int,
        *,
        user_id: int | None = None,
    ) -> sqlite3.Row | None:
        if user_id is not None:
            return conn.execute(
                """
                SELECT id, document_uid, workspace_id, user_id, filename, file_type,
                       file_path, file_size_bytes, status, created_at, updated_at,
                       processed_hash, page_count, extracted_char_count,
                       processing_error, processed_at,
                       vector_status, vector_chunk_count, indexed_hash,
                       embedding_model, indexing_error, indexed_at
                FROM documents
                WHERE id = ? AND workspace_id = ? AND user_id = ?
                """,
                (document_id, workspace_id, user_id),
            ).fetchone()
        return conn.execute(
            """
            SELECT id, document_uid, workspace_id, user_id, filename, file_type,
                   file_path, file_size_bytes, status, created_at, updated_at,
                   processed_hash, page_count, extracted_char_count,
                   processing_error, processed_at,
                   vector_status, vector_chunk_count, indexed_hash,
                   embedding_model, indexing_error, indexed_at
            FROM documents
            WHERE id = ? AND workspace_id = ? AND user_id IS NULL
            """,
            (document_id, workspace_id),
        ).fetchone()

    def list_documents(
        self, workspace_id: int, *, user_id: int | None = None
    ) -> list[DocumentRecord]:
        """Return uploaded documents in `workspace_id` enforcing user ownership."""
        with self.get_connection() as conn:
            ws = self._authorize_workspace(conn, workspace_id, user_id)
            if ws is None:
                return []
            if user_id is not None:
                rows = conn.execute(
                    """
                    SELECT id, document_uid, workspace_id, user_id, filename, file_type,
                           file_path, file_size_bytes, status, created_at, updated_at,
                           processed_hash, page_count, extracted_char_count,
                           processing_error, processed_at,
                           vector_status, vector_chunk_count, indexed_hash,
                           embedding_model, indexing_error, indexed_at
                    FROM documents
                    WHERE workspace_id = ? AND user_id = ?
                    ORDER BY created_at DESC, id DESC
                    """,
                    (workspace_id, user_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, document_uid, workspace_id, user_id, filename, file_type,
                           file_path, file_size_bytes, status, created_at, updated_at,
                           processed_hash, page_count, extracted_char_count,
                           processing_error, processed_at,
                           vector_status, vector_chunk_count, indexed_hash,
                           embedding_model, indexing_error, indexed_at
                    FROM documents
                    WHERE workspace_id = ? AND user_id IS NULL
                    ORDER BY created_at DESC, id DESC
                    """,
                    (workspace_id,),
                ).fetchall()
        return [_row_to_document(row) for row in rows]

    def get_document_by_id(
        self, workspace_id: int, document_id: int, *, user_id: int | None = None
    ) -> DocumentRecord | None:
        """Fetch document metadata by ID scoped to `workspace_id` and `user_id`."""
        with self.get_connection() as conn:
            ws = self._authorize_workspace(conn, workspace_id, user_id)
            if ws is None:
                return None
            row = self._select_document_row_by_id(
                conn, workspace_id, document_id, user_id=user_id
            )
        return _row_to_document(row) if row is not None else None

    def get_document_by_uid(
        self, workspace_id: int, document_uid: str, *, user_id: int | None = None
    ) -> DocumentRecord | None:
        """Fetch document metadata by unique `document_uid` scoped to `workspace_id` & `user_id`."""
        with self.get_connection() as conn:
            ws = self._authorize_workspace(conn, workspace_id, user_id)
            if ws is None:
                return None
            if user_id is not None:
                row = conn.execute(
                    """
                    SELECT id, document_uid, workspace_id, user_id, filename, file_type,
                           file_path, file_size_bytes, status, created_at, updated_at,
                           processed_hash, page_count, extracted_char_count,
                           processing_error, processed_at,
                           vector_status, vector_chunk_count, indexed_hash,
                           embedding_model, indexing_error, indexed_at
                    FROM documents
                    WHERE document_uid = ? AND workspace_id = ? AND user_id = ?
                    """,
                    (document_uid, workspace_id, user_id),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT id, document_uid, workspace_id, user_id, filename, file_type,
                           file_path, file_size_bytes, status, created_at, updated_at,
                           processed_hash, page_count, extracted_char_count,
                           processing_error, processed_at,
                           vector_status, vector_chunk_count, indexed_hash,
                           embedding_model, indexing_error, indexed_at
                    FROM documents
                    WHERE document_uid = ? AND workspace_id = ? AND user_id IS NULL
                    """,
                    (document_uid, workspace_id),
                ).fetchone()
        return _row_to_document(row) if row is not None else None

    def save_document_extraction(
        self,
        workspace_id: int,
        document_id: int,
        document_uid: str,
        processed_hash: str,
        pages: list[tuple[int, str]],
        total_page_count: int | None = None,
        *,
        user_id: int | None = None,
    ) -> DocumentRecord:
        """Persist extracted page texts and mark the document as `processed`."""
        now = _utc_now_iso()
        page_count = total_page_count if total_page_count is not None else len(pages)
        total_chars = sum(len(text) for _, text in pages)

        with self.get_connection() as conn:
            ws = self._authorize_workspace(conn, workspace_id, user_id)
            if ws is None:
                raise DatabaseError("Workspace access denied or workspace not found.")
            doc_row = self._select_document_row_by_id(
                conn, workspace_id, document_id, user_id=user_id
            )
            if doc_row is None:
                raise DatabaseError(f"Document #{document_id} was not found.")
            effective_user_id = (
                int(doc_row["user_id"]) if doc_row["user_id"] is not None else None
            )

            conn.execute(
                "DELETE FROM document_pages WHERE document_id = ? AND workspace_id = ?",
                (document_id, workspace_id),
            )
            for page_number, text_content in pages:
                conn.execute(
                    """
                    INSERT INTO document_pages (
                        document_id,
                        document_uid,
                        workspace_id,
                        user_id,
                        page_number,
                        text_content,
                        char_count,
                        created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        document_id,
                        document_uid,
                        workspace_id,
                        effective_user_id,
                        page_number,
                        text_content,
                        len(text_content),
                        now,
                    ),
                )
            cursor = conn.execute(
                """
                UPDATE documents
                SET status = ?,
                    processed_hash = ?,
                    page_count = ?,
                    extracted_char_count = ?,
                    processing_error = ?,
                    processed_at = ?,
                    vector_status = CASE
                        WHEN indexed_hash != '' AND indexed_hash != ? THEN 'stale'
                        ELSE vector_status
                    END,
                    updated_at = ?
                WHERE id = ? AND workspace_id = ?
                """,
                (
                    "processed",
                    processed_hash,
                    page_count,
                    total_chars,
                    "",
                    now,
                    processed_hash,
                    now,
                    document_id,
                    workspace_id,
                ),
            )
            if cursor.rowcount == 0:
                raise DatabaseError(f"Document #{document_id} was not found.")

            row = self._select_document_row_by_id(
                conn, workspace_id, document_id, user_id=user_id
            )

        if row is None:
            raise DatabaseError("Failed to reload processed document metadata.")
        return _row_to_document(row)

    def mark_document_processing_status(
        self,
        workspace_id: int,
        document_id: int,
        status: str,
        error_message: str,
        processed_hash: str = "",
        page_count: int = 0,
        clear_pages: bool = True,
        *,
        user_id: int | None = None,
    ) -> DocumentRecord | None:
        """Record a non-success PDF processing status (`no_text` or `failed`) and timestamp."""
        now = _utc_now_iso()
        with self.get_connection() as conn:
            ws = self._authorize_workspace(conn, workspace_id, user_id)
            if ws is None:
                return None
            doc_row = self._select_document_row_by_id(
                conn, workspace_id, document_id, user_id=user_id
            )
            if doc_row is None:
                return None
            if clear_pages:
                conn.execute(
                    "DELETE FROM document_pages WHERE document_id = ? AND workspace_id = ?",
                    (document_id, workspace_id),
                )
            conn.execute(
                """
                UPDATE documents
                SET status = ?,
                    processed_hash = ?,
                    page_count = ?,
                    extracted_char_count = ?,
                    processing_error = ?,
                    processed_at = ?,
                    updated_at = ?
                WHERE id = ? AND workspace_id = ?
                """,
                (
                    status,
                    processed_hash,
                    page_count,
                    0,
                    error_message,
                    now,
                    now,
                    document_id,
                    workspace_id,
                ),
            )
            row = self._select_document_row_by_id(
                conn, workspace_id, document_id, user_id=user_id
            )
        return _row_to_document(row) if row is not None else None

    def save_document_indexing_status(
        self,
        workspace_id: int,
        document_id: int,
        *,
        vector_status: str,
        vector_chunk_count: int,
        indexed_hash: str,
        embedding_model: str,
        indexing_error: str = "",
        indexed_at: str | None = None,
        user_id: int | None = None,
    ) -> DocumentRecord | None:
        """Persist Cycle 8 vector indexing status and chunk count in SQLite."""
        now = _utc_now_iso()
        effective_indexed_at = (
            indexed_at
            if indexed_at is not None
            else (now if vector_status in {"indexed", "failed"} else "")
        )
        with self.get_connection() as conn:
            ws = self._authorize_workspace(conn, workspace_id, user_id)
            if ws is None:
                return None
            doc_row = self._select_document_row_by_id(
                conn, workspace_id, document_id, user_id=user_id
            )
            if doc_row is None:
                return None
            conn.execute(
                """
                UPDATE documents
                SET vector_status = ?,
                    vector_chunk_count = ?,
                    indexed_hash = ?,
                    embedding_model = ?,
                    indexing_error = ?,
                    indexed_at = ?,
                    updated_at = ?
                WHERE id = ? AND workspace_id = ?
                """,
                (
                    vector_status,
                    max(0, int(vector_chunk_count)),
                    indexed_hash,
                    embedding_model,
                    indexing_error,
                    effective_indexed_at,
                    now,
                    document_id,
                    workspace_id,
                ),
            )
            row = self._select_document_row_by_id(
                conn, workspace_id, document_id, user_id=user_id
            )
        return _row_to_document(row) if row is not None else None

    def get_total_indexed_chunks(
        self, workspace_id: int, *, user_id: int | None = None
    ) -> int:
        """Return total indexed vector chunk count recorded for an authorized workspace."""
        with self.get_connection() as conn:
            ws = self._authorize_workspace(conn, workspace_id, user_id)
            if ws is None:
                return 0
            if user_id is not None:
                row = conn.execute(
                    """
                    SELECT COALESCE(SUM(vector_chunk_count), 0) AS total
                    FROM documents
                    WHERE workspace_id = ? AND user_id = ? AND vector_status = ?
                    """,
                    (workspace_id, user_id, "indexed"),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT COALESCE(SUM(vector_chunk_count), 0) AS total
                    FROM documents
                    WHERE workspace_id = ? AND user_id IS NULL AND vector_status = ?
                    """,
                    (workspace_id, "indexed"),
                ).fetchone()
        return int(row["total"]) if row is not None else 0

    def list_document_pages(
        self, workspace_id: int, document_id: int, *, user_id: int | None = None
    ) -> list[DocumentPageRecord]:
        """Return extracted pages for an authorized document ordered by `page_number`."""
        with self.get_connection() as conn:
            ws = self._authorize_workspace(conn, workspace_id, user_id)
            if ws is None:
                return []
            if user_id is not None:
                rows = conn.execute(
                    """
                    SELECT id, document_id, document_uid, workspace_id, user_id,
                           page_number, text_content, char_count, created_at
                    FROM document_pages
                    WHERE workspace_id = ? AND document_id = ? AND user_id = ?
                    ORDER BY page_number ASC
                    """,
                    (workspace_id, document_id, user_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, document_id, document_uid, workspace_id, user_id,
                           page_number, text_content, char_count, created_at
                    FROM document_pages
                    WHERE workspace_id = ? AND document_id = ? AND user_id IS NULL
                    ORDER BY page_number ASC
                    """,
                    (workspace_id, document_id),
                ).fetchall()
        return [_row_to_document_page(row) for row in rows]

    def get_total_extracted_pages(
        self, workspace_id: int, *, user_id: int | None = None
    ) -> int:
        """Return total number of extracted pages persisted in an authorized workspace."""
        with self.get_connection() as conn:
            ws = self._authorize_workspace(conn, workspace_id, user_id)
            if ws is None:
                return 0
            if user_id is not None:
                row = conn.execute(
                    "SELECT COUNT(*) AS total FROM document_pages WHERE workspace_id = ? AND user_id = ?",
                    (workspace_id, user_id),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT COUNT(*) AS total FROM document_pages WHERE workspace_id = ? AND user_id IS NULL",
                    (workspace_id,),
                ).fetchone()
        return int(row["total"]) if row is not None else 0

    def delete_document(
        self, workspace_id: int, document_id: int, *, user_id: int | None = None
    ) -> bool:
        """Delete document metadata by ID scoped to `workspace_id` and `user_id`."""
        with self.get_connection() as conn:
            ws = self._authorize_workspace(conn, workspace_id, user_id)
            if ws is None:
                return False
            if user_id is not None:
                cursor = conn.execute(
                    "DELETE FROM documents WHERE id = ? AND workspace_id = ? AND user_id = ?",
                    (document_id, workspace_id, user_id),
                )
            else:
                cursor = conn.execute(
                    "DELETE FROM documents WHERE id = ? AND workspace_id = ? AND user_id IS NULL",
                    (document_id, workspace_id),
                )
            return cursor.rowcount > 0

    def describe(self) -> dict[str, str | bool]:
        """Return safe metadata about the local SQLite database file."""
        exists = self.db_path.exists()
        return {
            "backend": "SQLite",
            "status": "Connected (SQLite active)" if exists else "Ready (uninitialized)",
            "path": str(self.db_path),
            "exists": exists,
        }
