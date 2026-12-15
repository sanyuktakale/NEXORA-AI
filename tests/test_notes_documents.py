"""Automated tests for Cycle 5 Notes CRUD, Document Management, and UI integration."""

from __future__ import annotations

import ast
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from components.navigation import NAV_STATE_KEY
from components.pages.auth import AUTH_SESSION_TOKEN_KEY
from config.settings import PROJECT_ROOT, Settings, reset_settings_cache
from database.sqlite_manager import SQLiteManager
from services.auth_service import AuthService
from services.document_service import DocumentService, DocumentValidationError
from services.notes_service import NotesService, NoteValidationError
from services.workspace_service import WorkspaceService


class TestNotesService(unittest.TestCase):
    """Verify Cycle 5 Notes CRUD, validation, timestamps, and persistence."""

    def test_create_list_edit_delete_notes_and_timestamps(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "nexora.db"
            manager = SQLiteManager(db_path)
            manager.initialize_database()
            ws = manager.ensure_default_workspace()
            service = NotesService(manager)

            created = service.create_note(
                workspace_id=ws.id,
                title="  Study Notes  ",
                content="Initial SQLite & Streamlit notes.",
                tags="python, sqlite, ",
            )
            self.assertEqual(created.title, "Study Notes")
            self.assertEqual(created.tags, "python, sqlite")
            self.assertTrue(created.created_at.endswith("Z"))
            self.assertTrue(created.updated_at.endswith("Z"))

            notes = service.list_notes(ws.id)
            self.assertEqual(len(notes), 1)
            self.assertEqual(notes[0].id, created.id)

            updated = service.update_note(
                workspace_id=ws.id,
                note_id=created.id,
                title="Updated Study Notes",
                content="Expanded note content.",
                tags="python, cycle5",
            )
            self.assertEqual(updated.id, created.id)
            self.assertEqual(updated.title, "Updated Study Notes")
            self.assertEqual(updated.content, "Expanded note content.")
            self.assertEqual(updated.tags, "python, cycle5")
            self.assertEqual(updated.created_at, created.created_at)
            self.assertGreaterEqual(updated.updated_at, created.created_at)

            self.assertTrue(service.delete_note(ws.id, created.id))
            self.assertIsNone(service.get_note(ws.id, created.id))
            self.assertEqual(service.list_notes(ws.id), [])
            self.assertFalse(service.delete_note(ws.id, created.id))

    def test_note_validation_and_parameterized_queries(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = SQLiteManager(Path(tmpdir) / "nexora.db")
            manager.initialize_database()
            ws = manager.ensure_default_workspace()
            service = NotesService(manager)

            with self.assertRaises(NoteValidationError):
                service.create_note(ws.id, "   ", "body")

            with self.assertRaises(NoteValidationError):
                service.update_note(ws.id, 9999, "Missing", "body")

            sql_payload = "Title'; DROP TABLE notes; --"
            note = service.create_note(ws.id, sql_payload, "content")
            fetched = service.get_note(ws.id, note.id)
            self.assertIsNotNone(fetched)
            assert fetched is not None
            self.assertEqual(fetched.title, sql_payload)
            self.assertIn("notes", manager.get_table_names())


class TestDocumentService(unittest.TestCase):
    """Verify Cycle 5 document validation, upload, duplicate handling, and deletion."""

    def test_upload_pdf_and_txt_and_persist_across_restart(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "data" / "nexora.db"
            storage_root = Path(tmpdir) / "data" / "documents"
            env = {
                "APP_ENV": "development",
                "APP_PORT": "8501",
                "SQLITE_DB_PATH": str(db_path),
            }

            with patch.dict(os.environ, env, clear=True):
                reset_settings_cache()
                settings_1 = Settings.from_env(env_file=Path("/nonexistent/.env"))
                ws_service_1 = WorkspaceService(settings_1)
                ws = ws_service_1.initialize_workspace()
                notes_svc_1 = NotesService(ws_service_1.sqlite_manager)
                doc_svc_1 = DocumentService(ws_service_1.sqlite_manager, storage_root)

                note = notes_svc_1.create_note(ws.id, "Persisted Note", "Keep across restart")
                pdf_doc = doc_svc_1.upload_document(
                    ws.id, "Architecture Guide.pdf", b"%PDF-1.4\nSample PDF"
                )
                txt_doc = doc_svc_1.upload_document(
                    ws.id, "summary.TXT", b"Plain text study summary."
                )

                self.assertTrue(pdf_doc.document_uid.startswith("doc_"))
                self.assertEqual(pdf_doc.filename, "Architecture_Guide.pdf")
                self.assertEqual(pdf_doc.file_type, "pdf")
                self.assertEqual(txt_doc.file_type, "txt")
                self.assertTrue(doc_svc_1.resolve_document_path(pdf_doc).is_file())
                self.assertTrue(doc_svc_1.resolve_document_path(txt_doc).is_file())

            # Simulate fresh app restart with new service instances.
            with patch.dict(os.environ, env, clear=True):
                reset_settings_cache()
                settings_2 = Settings.from_env(env_file=Path("/nonexistent/.env"))
                ws_service_2 = WorkspaceService(settings_2)
                ws_2 = ws_service_2.initialize_workspace()
                notes_svc_2 = NotesService(ws_service_2.sqlite_manager)
                doc_svc_2 = DocumentService(ws_service_2.sqlite_manager, storage_root)
                status_2 = ws_service_2.get_status()

                self.assertEqual(ws_2.id, ws.id)
                self.assertEqual(status_2.note_count, 1)
                self.assertEqual(status_2.document_count, 2)
                self.assertEqual(notes_svc_2.list_notes(ws_2.id)[0].id, note.id)
                loaded_docs = doc_svc_2.list_documents(ws_2.id)
                self.assertEqual({d.document_uid for d in loaded_docs}, {pdf_doc.document_uid, txt_doc.document_uid})

    def test_duplicate_filenames_do_not_overwrite_and_delete_is_isolated(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = SQLiteManager(Path(tmpdir) / "nexora.db")
            manager.initialize_database()
            ws = manager.ensure_default_workspace()
            service = DocumentService(manager, Path(tmpdir) / "documents")

            first = service.upload_document(ws.id, "notes.txt", b"first version")
            second = service.upload_document(ws.id, "notes.txt", b"second version")

            self.assertNotEqual(first.id, second.id)
            self.assertNotEqual(first.document_uid, second.document_uid)
            self.assertNotEqual(first.file_path, second.file_path)

            first_path = service.resolve_document_path(first)
            second_path = service.resolve_document_path(second)
            self.assertEqual(first_path.read_bytes(), b"first version")
            self.assertEqual(second_path.read_bytes(), b"second version")

            self.assertTrue(service.delete_document(ws.id, first.id))
            self.assertFalse(first_path.exists())
            self.assertTrue(second_path.exists())
            self.assertEqual(len(service.list_documents(ws.id)), 1)
            self.assertFalse(service.delete_document(ws.id, first.id))

    def test_rejects_unsupported_types_oversize_empty_and_path_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = SQLiteManager(Path(tmpdir) / "nexora.db")
            manager.initialize_database()
            ws = manager.ensure_default_workspace()
            service = DocumentService(
                manager,
                Path(tmpdir) / "documents",
                max_file_size_bytes=64,
            )

            for bad_name in (
                "script.py",
                "archive.zip",
                "malware.exe",
                "notes.docx",
                "no_extension",
                ".hidden.txt",
                "../escape.txt",
                "../../etc/passwd.txt",
                "nested/file.pdf",
                "nested\\file.txt",
                "bad\x00name.txt",
                "   ",
            ):
                with self.assertRaises(DocumentValidationError, msg=bad_name):
                    service.upload_document(ws.id, bad_name, b"hello")

            with self.assertRaises(DocumentValidationError):
                service.upload_document(ws.id, "empty.txt", b"")

            with self.assertRaises(DocumentValidationError):
                service.upload_document(ws.id, "large.txt", b"x" * 65)

            self.assertEqual(service.list_documents(ws.id), [])

    def test_document_service_never_executes_files_and_storage_is_gitignored(self) -> None:
        source = (PROJECT_ROOT / "services" / "document_service.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertNotIn("subprocess", imported)
        self.assertNotIn("os", imported)

        for candidate in (
            "data/documents/ws_1/doc_abc_sample.pdf",
            "data/documents/ws_1/doc_def_notes.txt",
            "data/nexora.db",
        ):
            res = subprocess.run(
                ["git", "check-ignore", "-q", candidate],
                cwd=PROJECT_ROOT,
                check=False,
            )
            self.assertEqual(res.returncode, 0, f"Expected '{candidate}' to be gitignored.")

    def test_legacy_cycle4_database_migrates_non_destructively(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "legacy.db"
            import sqlite3

            with sqlite3.connect(db_path) as conn:
                conn.execute(
                    """
                    CREATE TABLE workspaces (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        workspace_key TEXT NOT NULL UNIQUE,
                        name TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE documents (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        workspace_id INTEGER NOT NULL,
                        filename TEXT NOT NULL,
                        file_type TEXT NOT NULL,
                        file_path TEXT NOT NULL,
                        file_size_bytes INTEGER NOT NULL DEFAULT 0,
                        status TEXT NOT NULL DEFAULT 'pending',
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
            manager = SQLiteManager(db_path)
            manager.initialize_database()
            ws = manager.ensure_default_workspace()
            service = DocumentService(manager, Path(tmpdir) / "documents")
            doc = service.upload_document(ws.id, "migrated.txt", b"hello")
            self.assertTrue(doc.document_uid.startswith("doc_"))


class TestCycle5StreamlitUI(unittest.TestCase):
    """Verify Notes and My Documents Streamlit UI integration via AppTest."""

    @staticmethod
    def _auth_token(db_path: Path, secret: str = "") -> tuple[AuthService, WorkspaceService, object, object, str]:
        settings = Settings.from_env(env_file=Path("/nonexistent/.env"))
        ws_svc = WorkspaceService(settings)
        ws_svc.initialize_storage()
        auth_svc = AuthService(ws_svc.sqlite_manager, session_secret=secret)
        user = auth_svc.register_user("notesuser", "notes@example.com", "NotesPass123!")
        ws = ws_svc.ensure_user_workspace(user.id, display_name=user.display_name)
        login_res = auth_svc.login("notesuser", "NotesPass123!")
        return auth_svc, ws_svc, user, ws, login_res.token

    def test_notes_crud_flow_and_confirmation_in_streamlit(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "ui_test.db"
            with patch.dict(os.environ, {"SQLITE_DB_PATH": str(db_path)}, clear=False):
                reset_settings_cache()
                _, _, _, _, token = self._auth_token(db_path)
                app = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
                app.session_state[AUTH_SESSION_TOKEN_KEY] = token
                app.session_state[NAV_STATE_KEY] = "Notes"
                app.run(timeout=10)
                self.assertFalse(app.exception)

                # Create a note via the create form.
                app.text_input[0].set_value("Cycle 5 UI Note")
                app.text_input[1].set_value("ui, test")
                app.text_area[0].set_value("Created through Streamlit AppTest.")
                save_btn = next(b for b in app.button if b.label == "Save Note")
                save_btn.click().run(timeout=10)
                self.assertFalse(app.exception)
                self.assertTrue(
                    any("Saved note 'Cycle 5 UI Note'." in s.value for s in app.success)
                )

                # Edit the selected note via the edit form.
                edit_title = next(t for t in app.text_input if t.label == "Edit Title")
                edit_title.set_value("Cycle 5 UI Note Edited")
                update_btn = next(b for b in app.button if b.label == "Update Note")
                update_btn.click().run(timeout=10)
                self.assertFalse(app.exception)
                self.assertTrue(
                    any("Updated note 'Cycle 5 UI Note Edited'." in s.value for s in app.success)
                )

                # Two-step deletion with confirmation.
                del_btn = next(b for b in app.button if b.label == "Delete Note")
                del_btn.click().run(timeout=10)
                self.assertFalse(app.exception)
                self.assertTrue(len(app.warning) >= 1)

                confirm_btn = next(b for b in app.button if b.label == "Confirm Delete")
                confirm_btn.click().run(timeout=10)
                self.assertFalse(app.exception)
                self.assertTrue(
                    any("Deleted note 'Cycle 5 UI Note Edited'." in s.value for s in app.success)
                )

                reset_settings_cache()

    def test_documents_page_renders_upload_and_empty_state_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "ui_docs.db"
            with patch.dict(os.environ, {"SQLITE_DB_PATH": str(db_path)}, clear=False):
                reset_settings_cache()
                _, _, _, _, token = self._auth_token(db_path)
                app = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
                app.session_state[AUTH_SESSION_TOKEN_KEY] = token
                app.session_state[NAV_STATE_KEY] = "My Documents"
                app.run(timeout=10)
                self.assertFalse(app.exception)
                self.assertEqual(app.metric[0].label, "Uploaded Files")
                self.assertEqual(app.metric[0].value, "0")
                reset_settings_cache()

    def test_documents_page_lists_and_deletes_persisted_document_with_confirmation(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "ui_docs_del.db"
            with patch.dict(os.environ, {"SQLITE_DB_PATH": str(db_path)}, clear=False):
                reset_settings_cache()
                settings = Settings.from_env(env_file=Path("/nonexistent/.env"))
                _, ws_svc, user, ws, token = self._auth_token(db_path)
                doc_svc = DocumentService(
                    ws_svc.sqlite_manager, settings.data_dir / "documents"
                )
                doc = doc_svc.upload_document(
                    ws.id,
                    "ui_delete_test.txt",
                    b"Cycle 5 UI document deletion test",
                    user_id=user.id,
                )
                stored_path = doc_svc.resolve_document_path(doc, user_id=user.id)
                self.assertTrue(stored_path.is_file())

                app = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
                app.session_state[AUTH_SESSION_TOKEN_KEY] = token
                app.session_state[NAV_STATE_KEY] = "My Documents"
                app.run(timeout=10)
                self.assertFalse(app.exception)
                self.assertTrue(
                    any("ui_delete_test.txt" in m.value for m in app.markdown)
                )

                remove_btn = next(
                    b for b in app.button if b.key == f"request_delete_doc_{doc.id}"
                )
                remove_btn.click().run(timeout=10)
                self.assertFalse(app.exception)

                confirm_btn = next(
                    b for b in app.button if b.key == f"confirm_delete_doc_{doc.id}"
                )
                confirm_btn.click().run(timeout=10)
                self.assertFalse(app.exception)
                self.assertFalse(stored_path.exists())
                self.assertEqual(doc_svc.list_documents(ws.id, user_id=user.id), [])
                reset_settings_cache()


if __name__ == "__main__":
    unittest.main()
