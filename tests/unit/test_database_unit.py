"""Modular pytest unit tests for Cycle 4–14 SQLite database operations."""

from __future__ import annotations

from pathlib import Path
import sqlite3
import pytest

from database.sqlite_manager import DatabaseError, SQLiteManager

pytestmark = pytest.mark.unit


def test_sqlite_initialization_tables_and_connection_cleanup(
    sqlite_manager: SQLiteManager,
) -> None:
    tables = set(sqlite_manager.get_table_names())
    assert {
        "users",
        "user_sessions",
        "workspaces",
        "notes",
        "documents",
        "document_pages",
    }.issubset(tables)

    with sqlite_manager.get_connection() as conn:
        fk_mode = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        assert fk_mode == 1

    desc = sqlite_manager.describe()
    assert desc["backend"] == "SQLite"
    assert desc["exists"] is True


def test_parameterized_queries_treat_sql_injection_payloads_as_data(
    authenticated_users: dict,
    sqlite_manager: SQLiteManager,
) -> None:
    alice = authenticated_users["alice"]
    ws_alice = authenticated_users["ws_alice"]
    payload = "'; DROP TABLE notes; --"

    note = sqlite_manager.create_note(
        ws_alice.id, payload, content=payload, tags="security", user_id=alice.id
    )
    assert note.title == payload
    assert "notes" in sqlite_manager.get_table_names()
    fetched = sqlite_manager.get_note_by_id(ws_alice.id, note.id, user_id=alice.id)
    assert fetched is not None
    assert fetched.content == payload


def test_duplicate_workspace_key_raises_database_error(
    sqlite_manager: SQLiteManager,
) -> None:
    sqlite_manager.create_workspace("WS One", "unique_ws_key")
    with pytest.raises(DatabaseError):
        sqlite_manager.create_workspace("WS Two", "unique_ws_key")


def test_legacy_pre_auth_db_migration_preserves_and_quarantines_data(
    tmp_path: Path,
) -> None:
    legacy_db = tmp_path / "legacy.db"
    with sqlite3.connect(legacy_db) as conn:
        conn.executescript(
            """
            CREATE TABLE workspaces (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                workspace_key TEXT NOT NULL UNIQUE,
                name TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                workspace_id INTEGER NOT NULL,
                title TEXT NOT NULL,
                content TEXT NOT NULL DEFAULT '',
                tags TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                workspace_id INTEGER NOT NULL,
                filename TEXT NOT NULL,
                file_type TEXT NOT NULL,
                file_path TEXT NOT NULL,
                file_size_bytes INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'uploaded',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE document_pages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER NOT NULL,
                document_uid TEXT NOT NULL,
                workspace_id INTEGER NOT NULL,
                page_number INTEGER NOT NULL,
                text_content TEXT NOT NULL DEFAULT '',
                char_count INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );
            INSERT INTO workspaces VALUES (1, 'default', 'Legacy WS', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');
            INSERT INTO notes VALUES (1, 1, 'Legacy Note', 'Old content', '', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');
            INSERT INTO documents (id, workspace_id, filename, file_type, file_path, file_size_bytes, created_at, updated_at)
            VALUES (1, 1, 'old.pdf', 'pdf', 'ws_1/old.pdf', 100, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');
            """
        )

    mgr = SQLiteManager(legacy_db)
    mgr.initialize_database()
    quarantined = mgr.count_unclaimed_legacy_records()
    assert quarantined["workspaces"] == 1
    assert quarantined["notes"] == 1
    assert quarantined["documents"] == 1
    legacy_doc = mgr.get_document_by_id(1, 1, user_id=None)
    assert legacy_doc is not None
    assert legacy_doc.document_uid == "doc_legacy_1"
    assert legacy_doc.user_id is None


def test_sqlite_error_raised_when_path_points_to_directory(tmp_path: Path) -> None:
    mgr = SQLiteManager(tmp_path)  # directory instead of file
    with pytest.raises(DatabaseError):
        mgr.initialize_database()
