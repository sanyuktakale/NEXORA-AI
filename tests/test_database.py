"""Automated tests for Cycle 4 SQLite database and workspace persistence."""

from __future__ import annotations

import ast
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from config.settings import PROJECT_ROOT, Settings, reset_settings_cache
from database.sqlite_manager import (
    DEFAULT_WORKSPACE_KEY,
    DEFAULT_WORKSPACE_NAME,
    DatabaseError,
    SQLiteManager,
)
from services.workspace_service import WorkspaceService


class TestSQLiteManager(unittest.TestCase):
    """Verify SQLite initialization, workspace CRUD, persistence, and error handling."""

    def test_database_initialization_creates_expected_tables(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "data" / "nexora.db"
            manager = SQLiteManager(db_path)

            manager.initialize_database()
            # Re-running initialization must remain idempotent.
            manager.initialize_database()

            self.assertTrue(db_path.is_file())
            self.assertEqual(
                manager.get_table_names(),
                [
                    "document_pages",
                    "documents",
                    "notes",
                    "user_sessions",
                    "users",
                    "workspaces",
                ],
            )

    def test_schema_contains_no_secret_or_plaintext_auth_columns(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "nexora.db"
            manager = SQLiteManager(db_path)
            manager.initialize_database()

            forbidden_fragments = ("api_key", "secret", "raw_token")
            with manager.get_connection() as conn:
                for table_name in manager.get_table_names():
                    cols = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
                    col_names = [str(row["name"]).lower() for row in cols]
                    for col_name in col_names:
                        self.assertNotEqual(col_name, "password")
                        self.assertNotEqual(col_name, "token")
                        for fragment in forbidden_fragments:
                            self.assertNotIn(fragment, col_name)

    def test_ensure_default_workspace_avoids_duplicates_across_launches(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "nexora.db"
            manager = SQLiteManager(db_path)
            manager.initialize_database()

            first = manager.ensure_default_workspace()
            second = manager.ensure_default_workspace()
            third = manager.ensure_default_workspace(name="Different Name")

            self.assertEqual(first.id, second.id)
            self.assertEqual(first.id, third.id)
            self.assertEqual(first.workspace_key, DEFAULT_WORKSPACE_KEY)
            self.assertEqual(first.name, DEFAULT_WORKSPACE_NAME)
            self.assertEqual(first.created_at, third.created_at)
            self.assertTrue(first.created_at.endswith("Z"))
            self.assertEqual(len(manager.list_workspaces()), 1)

    def test_create_and_retrieve_workspace_records(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "nexora.db"
            manager = SQLiteManager(db_path)
            manager.initialize_database()

            created = manager.create_workspace(
                name="Research Workspace",
                workspace_key="research",
            )
            by_key = manager.get_workspace_by_key("research")
            by_id = manager.get_workspace_by_id(created.id)
            missing = manager.get_workspace_by_key("nonexistent")

            self.assertEqual(by_key, created)
            self.assertEqual(by_id, created)
            self.assertIsNone(missing)
            self.assertEqual(
                manager.get_workspace_counts(created.id),
                {"notes": 0, "documents": 0},
            )

    def test_persistence_across_application_restart(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "data" / "nexora.db"
            env = {
                "APP_ENV": "development",
                "APP_PORT": "8501",
                "SQLITE_DB_PATH": str(db_path),
            }

            with patch.dict(os.environ, env, clear=True):
                reset_settings_cache()
                settings_run1 = Settings.from_env(env_file=Path("/nonexistent/.env"))
                service_run1 = WorkspaceService(settings_run1)
                ws_run1 = service_run1.initialize_workspace()
                status_run1 = service_run1.get_status()

            # Simulate a full restart with fresh Settings, SQLiteManager, and Service.
            with patch.dict(os.environ, env, clear=True):
                reset_settings_cache()
                settings_run2 = Settings.from_env(env_file=Path("/nonexistent/.env"))
                service_run2 = WorkspaceService(settings_run2)
                ws_run2 = service_run2.initialize_workspace()
                status_run2 = service_run2.get_status()

            self.assertEqual(ws_run1.id, ws_run2.id)
            self.assertEqual(ws_run1.name, ws_run2.name)
            self.assertEqual(ws_run1.created_at, ws_run2.created_at)
            self.assertEqual(status_run2.workspace_id, ws_run1.id)
            self.assertEqual(status_run2.workspace_created_at, ws_run1.created_at)
            self.assertEqual(status_run2.document_count, 0)
            self.assertEqual(status_run2.note_count, 0)

    def test_parameterized_queries_treat_sql_payloads_as_data(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "nexora.db"
            manager = SQLiteManager(db_path)
            manager.initialize_database()

            injection_name = "Study'; DROP TABLE workspaces; --"
            created = manager.create_workspace(
                name=injection_name,
                workspace_key="injection-test",
            )
            fetched = manager.get_workspace_by_key("injection-test")

            self.assertIsNotNone(fetched)
            assert fetched is not None
            self.assertEqual(fetched.name, injection_name)
            self.assertEqual(created.id, fetched.id)
            self.assertIn("workspaces", manager.get_table_names())

    def test_sqlite_manager_source_uses_parameterized_queries(self) -> None:
        source_path = PROJECT_ROOT / "database" / "sqlite_manager.py"
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "execute"
                and node.args
            ):
                sql_arg = node.args[0]
                self.assertNotIsInstance(
                    sql_arg,
                    ast.JoinedStr,
                    "SQL execute() calls must not use f-string interpolation.",
                )

    def test_database_error_handling_for_invalid_paths_and_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            # Point db_path at an existing directory so sqlite3.connect fails cleanly.
            bad_db_path = Path(tmpdir) / "not_a_file"
            bad_db_path.mkdir()
            manager = SQLiteManager(bad_db_path)

            with self.assertRaises(DatabaseError):
                manager.initialize_database()

            valid_manager = SQLiteManager(Path(tmpdir) / "valid.db")
            valid_manager.initialize_database()
            with self.assertRaises(DatabaseError):
                valid_manager.ensure_default_workspace(name="   ", workspace_key="default")
            valid_manager.create_workspace(name="Dup", workspace_key="dup")
            with self.assertRaises(DatabaseError):
                valid_manager.create_workspace(name="Dup 2", workspace_key="dup")

    def test_local_database_files_are_excluded_from_git(self) -> None:
        for candidate in (
            "data/nexora.db",
            "data/nexora.db-wal",
            "data/nexora.db-shm",
            "data/nexora.db-journal",
        ):
            result = subprocess.run(
                ["git", "check-ignore", "-q", candidate],
                cwd=PROJECT_ROOT,
                check=False,
            )
            self.assertEqual(
                result.returncode,
                0,
                f"Expected '{candidate}' to be ignored by .gitignore.",
            )


if __name__ == "__main__":
    unittest.main()
