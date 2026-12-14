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
        document_uid TEXT NOT NULL UNIQUE,
        workspace_id INTEGER NOT NULL,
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
        FOREIGN KEY (workspace_id) REFERENCES workspaces(id) ON DELETE CASCADE
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS document_pages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        document_id INTEGER NOT NULL,
        document_uid TEXT NOT NULL,
        workspace_id INTEGER NOT NULL,
        page_number INTEGER NOT NULL,
        text_content TEXT NOT NULL DEFAULT '',
        char_count INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL,
        FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE,
        UNIQUE (document_id, page_number)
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
    """
    CREATE INDEX IF NOT EXISTS idx_document_pages_document_id
    ON document_pages(document_id)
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


def _row_to_note(row: sqlite3.Row) -> NoteRecord:
    """Convert a SQLite row into a typed `NoteRecord`."""
    return NoteRecord(
        id=int(row["id"]),
        workspace_id=int(row["workspace_id"]),
        title=str(row["title"]),
        content=str(row["content"]),
        tags=str(row["tags"]),
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
    )


def _row_to_document(row: sqlite3.Row) -> DocumentRecord:
    """Convert a SQLite row into a typed `DocumentRecord`."""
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
    )


def _row_to_document_page(row: sqlite3.Row) -> DocumentPageRecord:
    """Convert a SQLite row into a typed `DocumentPageRecord`."""
    return DocumentPageRecord(
        id=int(row["id"]),
        document_id=int(row["document_id"]),
        document_uid=str(row["document_uid"]),
        workspace_id=int(row["workspace_id"]),
        page_number=int(row["page_number"]),
        text_content=str(row["text_content"]),
        char_count=int(row["char_count"]),
        created_at=str(row["created_at"]),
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
            self._migrate_documents_table(conn)

    def _migrate_documents_table(self, conn: sqlite3.Connection) -> None:
        """Non-destructively add Cycle 5/7 columns to pre-existing databases."""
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

    def create_note(
        self,
        workspace_id: int,
        title: str,
        content: str,
        tags: str = "",
    ) -> NoteRecord:
        """Insert a new note into SQLite and return the persisted record."""
        now = _utc_now_iso()
        with self.get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO notes (workspace_id, title, content, tags, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (workspace_id, title, content, tags, now, now),
            )
            note_id = cursor.lastrowid
            row = conn.execute(
                """
                SELECT id, workspace_id, title, content, tags, created_at, updated_at
                FROM notes
                WHERE id = ? AND workspace_id = ?
                """,
                (note_id, workspace_id),
            ).fetchone()

        if row is None:
            raise DatabaseError("Failed to load newly created note.")
        return _row_to_note(row)

    def list_notes(self, workspace_id: int) -> list[NoteRecord]:
        """Return all notes in a workspace ordered from newest update to oldest."""
        with self.get_connection() as conn:
            rows = conn.execute(
                """
                SELECT id, workspace_id, title, content, tags, created_at, updated_at
                FROM notes
                WHERE workspace_id = ?
                ORDER BY updated_at DESC, id DESC
                """,
                (workspace_id,),
            ).fetchall()
        return [_row_to_note(row) for row in rows]

    def get_note_by_id(self, workspace_id: int, note_id: int) -> NoteRecord | None:
        """Fetch a single note by ID scoped to `workspace_id`."""
        with self.get_connection() as conn:
            row = conn.execute(
                """
                SELECT id, workspace_id, title, content, tags, created_at, updated_at
                FROM notes
                WHERE id = ? AND workspace_id = ?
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
    ) -> NoteRecord | None:
        """Update an existing note's fields and `updated_at` timestamp."""
        now = _utc_now_iso()
        with self.get_connection() as conn:
            cursor = conn.execute(
                """
                UPDATE notes
                SET title = ?, content = ?, tags = ?, updated_at = ?
                WHERE id = ? AND workspace_id = ?
                """,
                (title, content, tags, now, note_id, workspace_id),
            )
            if cursor.rowcount == 0:
                return None
            row = conn.execute(
                """
                SELECT id, workspace_id, title, content, tags, created_at, updated_at
                FROM notes
                WHERE id = ? AND workspace_id = ?
                """,
                (note_id, workspace_id),
            ).fetchone()
        return _row_to_note(row) if row is not None else None

    def delete_note(self, workspace_id: int, note_id: int) -> bool:
        """Delete a note by ID scoped to `workspace_id`. Return True if removed."""
        with self.get_connection() as conn:
            cursor = conn.execute(
                "DELETE FROM notes WHERE id = ? AND workspace_id = ?",
                (note_id, workspace_id),
            )
            return cursor.rowcount > 0

    def create_document(
        self,
        workspace_id: int,
        document_uid: str,
        filename: str,
        file_type: str,
        file_path: str,
        file_size_bytes: int,
        status: str = "uploaded",
    ) -> DocumentRecord:
        """Insert document metadata into SQLite and return the persisted record."""
        now = _utc_now_iso()
        with self.get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO documents (
                    document_uid,
                    workspace_id,
                    filename,
                    file_type,
                    file_path,
                    file_size_bytes,
                    status,
                    created_at,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    document_uid,
                    workspace_id,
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
            row = self._select_document_row_by_id(conn, workspace_id, int(doc_id or 0))

        if row is None:
            raise DatabaseError("Failed to load newly created document metadata.")
        return _row_to_document(row)

    @staticmethod
    def _select_document_row_by_id(
        conn: sqlite3.Connection, workspace_id: int, document_id: int
    ) -> sqlite3.Row | None:
        return conn.execute(
            """
            SELECT id, document_uid, workspace_id, filename, file_type,
                   file_path, file_size_bytes, status, created_at, updated_at,
                   processed_hash, page_count, extracted_char_count,
                   processing_error, processed_at,
                   vector_status, vector_chunk_count, indexed_hash,
                   embedding_model, indexing_error, indexed_at
            FROM documents
            WHERE id = ? AND workspace_id = ?
            """,
            (document_id, workspace_id),
        ).fetchone()

    def list_documents(self, workspace_id: int) -> list[DocumentRecord]:
        """Return all uploaded documents in a workspace ordered newest first."""
        with self.get_connection() as conn:
            rows = conn.execute(
                """
                SELECT id, document_uid, workspace_id, filename, file_type,
                       file_path, file_size_bytes, status, created_at, updated_at,
                       processed_hash, page_count, extracted_char_count,
                       processing_error, processed_at,
                       vector_status, vector_chunk_count, indexed_hash,
                       embedding_model, indexing_error, indexed_at
                FROM documents
                WHERE workspace_id = ?
                ORDER BY created_at DESC, id DESC
                """,
                (workspace_id,),
            ).fetchall()
        return [_row_to_document(row) for row in rows]

    def get_document_by_id(
        self, workspace_id: int, document_id: int
    ) -> DocumentRecord | None:
        """Fetch document metadata by primary key ID scoped to `workspace_id`."""
        with self.get_connection() as conn:
            row = self._select_document_row_by_id(conn, workspace_id, document_id)
        return _row_to_document(row) if row is not None else None

    def get_document_by_uid(
        self, workspace_id: int, document_uid: str
    ) -> DocumentRecord | None:
        """Fetch document metadata by unique `document_uid` scoped to `workspace_id`."""
        with self.get_connection() as conn:
            row = conn.execute(
                """
                SELECT id, document_uid, workspace_id, filename, file_type,
                       file_path, file_size_bytes, status, created_at, updated_at,
                       processed_hash, page_count, extracted_char_count,
                       processing_error, processed_at,
                       vector_status, vector_chunk_count, indexed_hash,
                       embedding_model, indexing_error, indexed_at
                FROM documents
                WHERE document_uid = ? AND workspace_id = ?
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
    ) -> DocumentRecord:
        """Persist extracted page texts and mark the document as `processed`."""
        now = _utc_now_iso()
        page_count = total_page_count if total_page_count is not None else len(pages)
        total_chars = sum(len(text) for _, text in pages)

        with self.get_connection() as conn:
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
                        page_number,
                        text_content,
                        char_count,
                        created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        document_id,
                        document_uid,
                        workspace_id,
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

            row = self._select_document_row_by_id(conn, workspace_id, document_id)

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
    ) -> DocumentRecord | None:
        """Record a non-success PDF processing status (`no_text` or `failed`) and timestamp."""
        now = _utc_now_iso()
        with self.get_connection() as conn:
            if clear_pages:
                conn.execute(
                    "DELETE FROM document_pages WHERE document_id = ? AND workspace_id = ?",
                    (document_id, workspace_id),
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
            if cursor.rowcount == 0:
                return None

            row = self._select_document_row_by_id(conn, workspace_id, document_id)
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
    ) -> DocumentRecord | None:
        """Persist Cycle 8 vector indexing status and chunk count in SQLite."""
        now = _utc_now_iso()
        effective_indexed_at = (
            indexed_at
            if indexed_at is not None
            else (now if vector_status in {"indexed", "failed"} else "")
        )
        with self.get_connection() as conn:
            cursor = conn.execute(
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
            if cursor.rowcount == 0:
                return None
            row = self._select_document_row_by_id(conn, workspace_id, document_id)
        return _row_to_document(row) if row is not None else None

    def get_total_indexed_chunks(self, workspace_id: int) -> int:
        """Return total indexed vector chunk count recorded for a workspace."""
        with self.get_connection() as conn:
            row = conn.execute(
                """
                SELECT COALESCE(SUM(vector_chunk_count), 0) AS total
                FROM documents
                WHERE workspace_id = ? AND vector_status = ?
                """,
                (workspace_id, "indexed"),
            ).fetchone()
        return int(row["total"]) if row is not None else 0

    def list_document_pages(
        self, workspace_id: int, document_id: int
    ) -> list[DocumentPageRecord]:
        """Return extracted pages for a document ordered by `page_number`."""
        with self.get_connection() as conn:
            rows = conn.execute(
                """
                SELECT id, document_id, document_uid, workspace_id,
                       page_number, text_content, char_count, created_at
                FROM document_pages
                WHERE workspace_id = ? AND document_id = ?
                ORDER BY page_number ASC
                """,
                (workspace_id, document_id),
            ).fetchall()
        return [_row_to_document_page(row) for row in rows]

    def get_total_extracted_pages(self, workspace_id: int) -> int:
        """Return total number of extracted pages persisted in a workspace."""
        with self.get_connection() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS total FROM document_pages WHERE workspace_id = ?",
                (workspace_id,),
            ).fetchone()
        return int(row["total"]) if row is not None else 0

    def delete_document(self, workspace_id: int, document_id: int) -> bool:
        """Delete document metadata by ID scoped to `workspace_id`."""
        with self.get_connection() as conn:
            cursor = conn.execute(
                "DELETE FROM documents WHERE id = ? AND workspace_id = ?",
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
