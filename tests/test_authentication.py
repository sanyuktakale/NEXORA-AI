"""Automated tests for Cycle 14 user authentication, session security, migration, and isolation."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import io
import math
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pypdf import PdfWriter
from streamlit.testing.v1 import AppTest

from components.navigation import NAV_STATE_KEY, PAGES
from components.pages.ai_chat import CHAT_HISTORY_KEY
from components.pages.auth import AUTH_SESSION_TOKEN_KEY
from config.settings import PROJECT_ROOT, Settings, reset_settings_cache
from database.sqlite_manager import SQLiteManager
from database.vector_store import VectorStoreManager
from services.agent_service import AgentService
from services.ai_service import AIService
from services.ai_tools_service import AIToolsService
from services.auth_service import (
    AuthenticationError,
    AuthService,
    AuthValidationError,
    hash_password,
    verify_password,
)
from services.chunking_service import TextChunker
from services.document_service import DocumentService
from services.embedding_service import (
    DEFAULT_EMBEDDING_DIMENSION,
    DEFAULT_EMBEDDING_MODEL,
    EmbeddingService,
)
from services.indexing_service import VectorIndexingService
from services.notes_service import NotesService, NoteValidationError
from services.pdf_service import PDFProcessingService
from services.rag_service import RAGService
from services.semantic_search_service import SemanticSearchService
from services.workspace_service import WorkspaceService


class _KeywordEmbedModel:
    """Fast deterministic 384D embedder isolating user-A vs user-B topics."""

    def get_sentence_embedding_dimension(self) -> int:
        return DEFAULT_EMBEDDING_DIMENSION

    def encode(
        self,
        texts: list[str],
        *,
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * DEFAULT_EMBEDDING_DIMENSION
            lower = text.lower()
            if "apollo" in lower or "secret" in lower or "atlas" in lower:
                vec[0] = 10.0
            if "billing" in lower or "invoice" in lower:
                vec[1] = 10.0
            vec[2] = 0.5
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


def _make_pdf_bytes(text: str) -> bytes:
    writer = PdfWriter()
    page = writer.add_blank_page(width=400, height=400)
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_ref = writer._add_object(font)
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
    )
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = DecodedStreamObject()
    stream.set_data(f"BT /F1 12 Tf 40 320 Td ({escaped}) Tj ET".encode("latin-1"))
    page[NameObject("/Contents")] = writer._add_object(stream)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


class TestAuthServiceSecurity(unittest.TestCase):
    """Verify scrypt hashing, registration, login, logout, expiry, and secret safety."""

    def test_auth_service_does_not_import_streamlit(self) -> None:
        script = (
            "import sys; "
            "from services import auth_service; "
            "assert 'streamlit' not in sys.modules"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_scrypt_password_hashing_salts_and_constant_time_verify(self) -> None:
        pw = "StrongPassword123!"
        hash_a = hash_password(pw)
        hash_b = hash_password(pw)
        self.assertTrue(hash_a.startswith("scrypt$"))
        self.assertNotEqual(hash_a, hash_b)
        self.assertNotIn(pw, hash_a)
        self.assertTrue(verify_password(pw, hash_a))
        self.assertFalse(verify_password("WrongPassword123!", hash_a))
        self.assertFalse(verify_password(pw, "malformed-hash"))

    def test_registration_validation_duplicate_rejection_and_no_plaintext(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "nexora.db"
            mgr = SQLiteManager(db_path)
            mgr.initialize_database()
            auth = AuthService(mgr, session_secret="test-env-auth-secret-123")

            for bad_args in (
                ("ab", "u@example.com", "ValidPass123"),  # username too short
                ("bad user!", "u@example.com", "ValidPass123"),  # invalid chars
                ("validuser", "not-an-email", "ValidPass123"),  # bad email
                ("validuser", "u@example.com", "short1"),  # short password
                ("validuser", "u@example.com", "NoDigitsHere"),  # missing digit
                ("validuser", "u@example.com", "12345678"),  # missing letter
            ):
                with self.assertRaises(AuthValidationError):
                    auth.register_user(*bad_args)

            raw_pw = "UniqueSecretPass99!"
            user = auth.register_user(
                "Sanyukta_Kale",
                "Sanyukta@Example.com",
                raw_pw,
                display_name="Sanyukta Kale",
            )
            self.assertEqual(user.username, "sanyukta_kale")
            self.assertEqual(user.email, "sanyukta@example.com")
            self.assertEqual(user.display_name, "Sanyukta Kale")
            self.assertNotIn(raw_pw, repr(user))

            # SQLite stores scrypt digest only, never plaintext password.
            with mgr.get_connection() as conn:
                row = conn.execute(
                    "SELECT password_hash FROM users WHERE id = ?", (user.id,)
                ).fetchone()
            assert row is not None
            self.assertNotEqual(row["password_hash"], raw_pw)
            self.assertTrue(str(row["password_hash"]).startswith("scrypt$"))

            # Isolated workspace created automatically for new user.
            ws = mgr.get_workspace_by_key(f"user_{user.id}", user_id=user.id)
            self.assertIsNotNone(ws)
            assert ws is not None
            self.assertEqual(ws.user_id, user.id)

            # Duplicate username or email rejected cleanly.
            with self.assertRaises(AuthValidationError):
                auth.register_user("sanyukta_kale", "other@example.com", raw_pw)
            with self.assertRaises(AuthValidationError):
                auth.register_user("other_user", "sanyukta@example.com", raw_pw)

    def test_login_logout_expiration_and_log_secret_exclusion(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "nexora.db"
            mgr = SQLiteManager(db_path)
            mgr.initialize_database()
            secret = "top-secret-hmac-signing-key-value"
            raw_pw = "SecurePass2026!"
            auth = AuthService(mgr, session_secret=secret, session_ttl_seconds=3600)
            auth.register_user("raj", "raj@example.com", raw_pw)

            with self.assertLogs("nexora.services.auth", level="INFO") as log_ctx:
                login_res = auth.login("raj@example.com", raw_pw)
                self.assertTrue(login_res.token)
                self.assertNotIn(login_res.token, repr(login_res))

                active = auth.validate_session(login_res.token)
                self.assertIsNotNone(active)
                assert active is not None
                self.assertEqual(active.user.username, "raj")

                # Raw token must NOT appear in database (only HMAC-SHA256 digest stored).
                with mgr.get_connection() as conn:
                    sess_row = conn.execute(
                        "SELECT session_digest FROM user_sessions WHERE id = ?",
                        (active.session_id,),
                    ).fetchone()
                assert sess_row is not None
                self.assertNotEqual(sess_row["session_digest"], login_res.token)

                # Invalid password and unknown account fail safely without leaking account presence.
                with self.assertRaises(AuthenticationError) as bad_pw:
                    auth.login("raj", "WrongPass999!")
                with self.assertRaises(AuthenticationError) as bad_user:
                    auth.login("nobody", raw_pw)
                self.assertEqual(str(bad_pw.exception), str(bad_user.exception))

                # Tampered token rejected, wrong signing secret rejected.
                self.assertIsNone(auth.validate_session(login_res.token + "x"))
                other_auth = AuthService(mgr, session_secret="different-signing-key")
                self.assertIsNone(other_auth.validate_session(login_res.token))

                # Expired session automatically revokes and denies access.
                future = datetime.now(timezone.utc) + timedelta(hours=2)
                self.assertIsNone(auth.validate_session(login_res.token, now=future))
                # Token stays revoked afterward even if checked back at current time.
                self.assertIsNone(auth.validate_session(login_res.token))

                # Fresh login followed by explicit logout invalidates server-side session.
                login_2 = auth.login("raj", raw_pw)
                self.assertIsNotNone(auth.validate_session(login_2.token))
                self.assertTrue(auth.logout(login_2.token))
                self.assertIsNone(auth.validate_session(login_2.token))

            logs = "\n".join(log_ctx.output)
            self.assertNotIn(raw_pw, logs)
            self.assertNotIn(secret, logs)
            self.assertNotIn(login_res.token, logs)
            self.assertNotIn(login_2.token, logs)


class TestUserIsolationAndMigration(unittest.TestCase):
    """Verify cross-user DB, file, ChromaDB, RAG, Agent isolation & safe legacy migration."""

    def test_cross_user_isolation_across_notes_documents_search_rag_and_agent(self) -> None:
        fake_embed = _KeywordEmbedModel()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            settings = Settings(
                app_name="NEXORA AI",
                app_env="test",
                app_port=8501,
                data_dir=tmp / "data",
                assets_dir=tmp / "assets",
                sqlite_db_path=tmp / "data" / "nexora.db",
                chroma_db_path=tmp / "chroma_db",
                gemini_api_key="fake-gemini-key",
                embedding_model=DEFAULT_EMBEDDING_MODEL,
                chunk_size=200,
                chunk_overlap=30,
            )
            ws_svc = WorkspaceService(settings)
            ws_svc.initialize_storage()
            db = ws_svc.sqlite_manager
            vs = ws_svc.vector_store
            auth = AuthService(db, session_secret="isolation-secret")

            user_a = auth.register_user("alice", "alice@example.com", "AlicePass123!")
            user_b = auth.register_user("bob", "bob@example.com", "BobPass123!")
            ws_a = ws_svc.ensure_user_workspace(user_a.id, display_name=user_a.display_name)
            ws_b = ws_svc.ensure_user_workspace(user_b.id, display_name=user_b.display_name)

            notes_svc = NotesService(db)
            doc_svc = DocumentService(db, settings.data_dir / "documents", vector_store=vs)
            pdf_svc = PDFProcessingService(db, doc_svc)
            idx_svc = VectorIndexingService(
                db,
                vs,
                TextChunker(chunk_size=200, chunk_overlap=30),
                EmbeddingService(model_name=DEFAULT_EMBEDDING_MODEL, model=fake_embed),
            )
            search_svc = SemanticSearchService(
                db,
                vs,
                EmbeddingService(model_name=DEFAULT_EMBEDDING_MODEL, model=fake_embed),
                default_min_similarity=0.0,
            )
            ai_svc = AIService(
                settings,
                client=SimpleNamespace(
                    models=SimpleNamespace(
                        generate_content=lambda **_kw: SimpleNamespace(text="Grounded [Source 1].")
                    )
                ),
            )
            rag_svc = RAGService(
                db,
                vs,
                EmbeddingService(model_name=DEFAULT_EMBEDDING_MODEL, model=fake_embed),
                ai_svc,
            )
            agent_svc = AgentService(ai_svc, AIToolsService(ai_svc), search_svc)

            # Alice creates a private note and an indexed PDF containing Project Apollo details.
            note_a = notes_svc.create_note(
                ws_a.id,
                "Alice Secret Roadmap",
                "Project Apollo secret launch key = ALPHA-99.",
                user_id=user_a.id,
            )
            doc_a = doc_svc.upload_document(
                ws_a.id,
                "apollo_secret.pdf",
                _make_pdf_bytes("Project Apollo secret launch specification for Alice."),
                user_id=user_a.id,
            )
            pdf_svc.process_document(ws_a.id, doc_a.id, user_id=user_a.id)
            idx_svc.index_document(ws_a.id, doc_a.id, user_id=user_a.id)

            # Bob cannot read, modify, or delete Alice's note (even if Bob targets ws_a.id).
            self.assertEqual(notes_svc.list_notes(ws_b.id, user_id=user_b.id), [])
            self.assertEqual(notes_svc.list_notes(ws_a.id, user_id=user_b.id), [])
            self.assertIsNone(notes_svc.get_note(ws_a.id, note_a.id, user_id=user_b.id))
            with self.assertRaises(NoteValidationError):
                notes_svc.update_note(
                    ws_a.id, note_a.id, "Hijacked", "Bad content", user_id=user_b.id
                )
            self.assertFalse(notes_svc.delete_note(ws_a.id, note_a.id, user_id=user_b.id))
            # Unscoped user_id=None cannot bypass user-owned workspace either.
            self.assertIsNone(notes_svc.get_note(ws_a.id, note_a.id, user_id=None))

            # Bob cannot list, fetch, resolve path, extract pages, index, or delete Alice's document.
            self.assertEqual(doc_svc.list_documents(ws_a.id, user_id=user_b.id), [])
            self.assertIsNone(doc_svc.get_document(ws_a.id, doc_a.id, user_id=user_b.id))
            with self.assertRaises(Exception):
                doc_svc.resolve_document_path(doc_a, user_id=user_b.id)
            self.assertEqual(
                pdf_svc.get_extracted_pages(ws_a.id, doc_a.id, user_id=user_b.id), []
            )
            self.assertFalse(doc_svc.delete_document(ws_a.id, doc_a.id, user_id=user_b.id))

            # Cross-user ChromaDB retrieval blocked for both Bob's own workspace AND Alice's workspace ID.
            self.assertEqual(
                search_svc.search(ws_b.id, "Project Apollo secret", user_id=user_b.id).matches,
                [],
            )
            self.assertEqual(
                search_svc.search(ws_a.id, "Project Apollo secret", user_id=user_b.id).matches,
                [],
            )
            self.assertEqual(
                vs.query_similar_chunks(
                    fake_embed.encode(["Project Apollo secret"])[0],
                    workspace_id=ws_a.id,
                    user_id=user_b.id,
                ),
                [],
            )
            # RAG cross-user access denied cleanly (Bob gets 0 sources).
            bob_rag = rag_svc.ask_question(ws_a.id, "Project Apollo?", user_id=user_b.id)
            self.assertEqual(bob_rag.sources, [])
            self.assertTrue(bob_rag.insufficient_context)
            with self.assertRaises(Exception):
                rag_svc.ask_question(
                    ws_a.id, "Project Apollo?", document_id=doc_a.id, user_id=user_b.id
                )

            # Controlled AI Agent querying search_documents on Bob's session finds 0 of Alice's chunks.
            agent_ai = AIService(
                settings,
                client=SimpleNamespace(
                    models=SimpleNamespace(
                        generate_content=lambda **_kw: SimpleNamespace(
                            text=(
                                '{"decision": "use_tool", "tool_name": "search_documents", '
                                '"arguments": {"query": "Project Apollo secret"}}'
                            )
                        )
                        if not getattr(_kw.get("contents", [None])[0], "_done", False)
                        else None
                    )
                ),
            )
            # Deterministic 2-turn agent check for Bob attempting to search Alice's workspace.
            turns = [
                '{"decision": "use_tool", "tool_name": "search_documents", "arguments": {"query": "Project Apollo secret"}}',
                '{"decision": "final_answer", "answer": "No accessible documents matched."}',
            ]
            turn_ai = AIService(
                settings,
                client=SimpleNamespace(
                    models=SimpleNamespace(
                        generate_content=lambda **_kw: SimpleNamespace(text=turns.pop(0))
                    )
                ),
            )
            bob_agent = AgentService(turn_ai, AIToolsService(turn_ai), search_svc)
            agent_resp = bob_agent.run(
                "Search Project Apollo secret",
                workspace_id=ws_a.id,
                user_id=user_b.id,
            )
            self.assertEqual(agent_resp.retrieved_sources, ())

            # Alice still retains full access to her own note, document, and search results.
            alice_search = search_svc.search(
                ws_a.id, "Project Apollo secret", user_id=user_a.id
            )
            self.assertEqual(len(alice_search.matches), 1)
            self.assertEqual(alice_search.matches[0].document_id, doc_a.id)

    def test_pre_authentication_migration_quarantines_legacy_data_safely(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            db_path = tmp / "data" / "legacy.db"
            db_path.parent.mkdir(parents=True, exist_ok=True)
            chroma_dir = tmp / "chroma_db"

            # Build an authentic pre-Cycle-14 SQLite schema (no users/user_sessions/user_id).
            with sqlite3.connect(db_path) as conn:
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
                        document_uid TEXT NOT NULL UNIQUE,
                        workspace_id INTEGER NOT NULL,
                        filename TEXT NOT NULL,
                        file_type TEXT NOT NULL,
                        file_path TEXT NOT NULL,
                        file_size_bytes INTEGER NOT NULL DEFAULT 0,
                        status TEXT NOT NULL DEFAULT 'processed',
                        processed_hash TEXT NOT NULL DEFAULT 'abc',
                        page_count INTEGER NOT NULL DEFAULT 1,
                        extracted_char_count INTEGER NOT NULL DEFAULT 30,
                        processing_error TEXT NOT NULL DEFAULT '',
                        processed_at TEXT NOT NULL DEFAULT '2026-01-01T00:00:00Z',
                        vector_status TEXT NOT NULL DEFAULT 'indexed',
                        vector_chunk_count INTEGER NOT NULL DEFAULT 1,
                        indexed_hash TEXT NOT NULL DEFAULT 'idx',
                        embedding_model TEXT NOT NULL DEFAULT 'all-MiniLM-L6-v2',
                        indexing_error TEXT NOT NULL DEFAULT '',
                        indexed_at TEXT NOT NULL DEFAULT '2026-01-01T00:00:00Z',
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
                    INSERT INTO workspaces VALUES (1, 'default', 'NEXORA Personal Workspace', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');
                    INSERT INTO notes VALUES (1, 1, 'Legacy Private Note', 'Secret legacy data', '', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');
                    INSERT INTO documents (id, document_uid, workspace_id, filename, file_type, file_path, file_size_bytes, created_at, updated_at)
                    VALUES (1, 'doc_legacy_001', 1, 'legacy_confidential.pdf', 'pdf', 'ws_1/doc_legacy_001_legacy.pdf', 120, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z');
                    INSERT INTO document_pages VALUES (1, 1, 'doc_legacy_001', 1, 1, 'Legacy confidential PDF page', 28, '2026-01-01T00:00:00Z');
                    """
                )

            # Seed a legacy ChromaDB chunk without `user_id` metadata.
            fake_embed = _KeywordEmbedModel()
            vs = VectorStoreManager(chroma_dir)
            legacy_chunk = SimpleNamespace(
                chunk_id="doc_legacy_001_p1_c0",
                document_id=1,
                document_uid="doc_legacy_001",
                workspace_id=1,
                page_number=1,
                chunk_index=0,
                text="Project Apollo legacy confidential text.",
                char_count=40,
                filename="legacy_confidential.pdf",
                source_hash="abc",
            )
            legacy_doc_rec = SimpleNamespace(
                id=1,
                document_uid="doc_legacy_001",
                workspace_id=1,
                filename="legacy_confidential.pdf",
                processed_hash="abc",
                user_id=None,
            )
            vs.add_document_chunks(
                legacy_doc_rec,  # type: ignore[arg-type]
                [legacy_chunk],
                fake_embed.encode([legacy_chunk.text]),
                embedding_model=DEFAULT_EMBEDDING_MODEL,
            )

            # Run Cycle 14 initialization/migration.
            mgr = SQLiteManager(db_path)
            mgr.initialize_database()

            # Legacy rows remain intact AND unclaimed (`user_id IS NULL`).
            self.assertEqual(
                mgr.count_unclaimed_legacy_records(),
                {"workspaces": 1, "notes": 1, "documents": 1, "document_pages": 1},
            )

            # Registering the first new user must NOT silently hand them legacy records.
            auth = AuthService(mgr, session_secret="migrate-secret")
            new_user = auth.register_user("firstuser", "first@example.com", "FirstPass123!")
            new_ws = mgr.get_workspace_by_key(f"user_{new_user.id}", user_id=new_user.id)
            assert new_ws is not None
            self.assertNotEqual(new_ws.id, 1)

            notes_svc = NotesService(mgr)
            doc_svc = DocumentService(mgr, tmp / "data" / "documents", vector_store=vs)
            search_svc = SemanticSearchService(
                mgr,
                vs,
                EmbeddingService(model_name=DEFAULT_EMBEDDING_MODEL, model=fake_embed),
                default_min_similarity=0.0,
            )
            self.assertEqual(notes_svc.list_notes(new_ws.id, user_id=new_user.id), [])
            self.assertEqual(notes_svc.list_notes(1, user_id=new_user.id), [])
            self.assertEqual(doc_svc.list_documents(new_ws.id, user_id=new_user.id), [])
            self.assertEqual(doc_svc.list_documents(1, user_id=new_user.id), [])
            self.assertEqual(
                search_svc.search(1, "Project Apollo", user_id=new_user.id).matches, []
            )
            # Legacy records stayed preserved (count unchanged).
            self.assertEqual(
                mgr.count_unclaimed_legacy_records(),
                {"workspaces": 1, "notes": 1, "documents": 1, "document_pages": 1},
            )


class TestAuthStreamlitUI(unittest.TestCase):
    """Verify UI access gating, login, registration, logout state cleanup, and isolation."""

    def test_unauthenticated_access_to_private_pages_is_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            env = {
                k: v
                for k, v in os.environ.items()
                if k not in {"GEMINI_API_KEY", "GNANI_API_KEY"}
            }
            env["SQLITE_DB_PATH"] = str(Path(tmpdir) / "gate_test.db")
            env["AUTH_SECRET_KEY"] = "gate-test-secret"

            with patch.dict(os.environ, env, clear=True), patch("config.settings.load_dotenv"):
                reset_settings_cache()
                for target_page in PAGES:
                    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
                    app.session_state[NAV_STATE_KEY] = target_page
                    app.run(timeout=10)
                    self.assertFalse(app.exception)
                    # Unauthenticated view stays on Sign In screen with zero private widgets/sidebar pages.
                    self.assertEqual(len(app.sidebar.radio), 0)
                    self.assertTrue(
                        any("Sign In to NEXORA AI" in m.value for m in app.markdown),
                        f"Expected auth gate for unauthenticated access to {target_page}.",
                    )

                # Tampered / invalid token is also rejected and cleared cleanly.
                tampered = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
                tampered.session_state[AUTH_SESSION_TOKEN_KEY] = "forged-token-value"
                tampered.session_state[NAV_STATE_KEY] = "Notes"
                tampered.run(timeout=10)
                self.assertFalse(tampered.exception)
                self.assertNotIn(AUTH_SESSION_TOKEN_KEY, tampered.session_state)
                self.assertTrue(
                    any("expired or could not be verified" in w.value for w in tampered.warning)
                )
                reset_settings_cache()

    def test_ui_register_login_and_logout_clears_private_session_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            env = {
                k: v
                for k, v in os.environ.items()
                if k not in {"GEMINI_API_KEY", "GNANI_API_KEY"}
            }
            env["SQLITE_DB_PATH"] = str(Path(tmpdir) / "ui_auth.db")
            env["AUTH_SECRET_KEY"] = "ui-auth-test-secret-key"

            with patch.dict(os.environ, env, clear=True), patch("config.settings.load_dotenv"):
                reset_settings_cache()
                app = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run(timeout=10)
                self.assertFalse(app.exception)

                # Invalid login shows clean error banner.
                next(t for t in app.text_input if t.key == "auth_login_identifier").set_value("sanyukta")
                next(t for t in app.text_input if t.key == "auth_login_password").set_value("WrongPass1!")
                next(b for b in app.button if b.label == "Sign In").click().run(timeout=10)
                self.assertEqual(len(app.error), 1)
                self.assertNotIn(AUTH_SESSION_TOKEN_KEY, app.session_state)

                # Register a new account via the Create Account tab.
                next(t for t in app.text_input if t.key == "auth_reg_username").set_value("sanyukta")
                next(t for t in app.text_input if t.key == "auth_reg_email").set_value("sanyukta@example.com")
                next(t for t in app.text_input if t.key == "auth_reg_display_name").set_value("Sanyukta Kale")
                next(t for t in app.text_input if t.key == "auth_reg_password").set_value("StrongPass123!")
                next(t for t in app.text_input if t.key == "auth_reg_confirm").set_value("StrongPass123!")
                next(b for b in app.button if b.label == "Create Account").click().run(timeout=10)
                self.assertFalse(app.exception)
                self.assertTrue(any("Account created" in s.value for s in app.success))

                # Sign in with the newly registered account.
                next(t for t in app.text_input if t.key == "auth_login_identifier").set_value("sanyukta")
                next(t for t in app.text_input if t.key == "auth_login_password").set_value("StrongPass123!")
                next(b for b in app.button if b.label == "Sign In").click().run(timeout=10)
                self.assertFalse(app.exception)
                self.assertIn(AUTH_SESSION_TOKEN_KEY, app.session_state)
                self.assertEqual(tuple(app.sidebar.radio[0].options), PAGES)
                self.assertTrue(
                    any("Sanyukta Kale" in m.value for m in app.caption)
                )

                # Populate cached chat state, then log out: both token & private state must vanish.
                app.session_state[CHAT_HISTORY_KEY] = [{"role": "user", "content": "Private msg"}]
                logout_btn = next(b for b in app.sidebar.button if b.key == "sidebar_logout_btn")
                logout_btn.click().run(timeout=10)
                self.assertFalse(app.exception)
                self.assertNotIn(AUTH_SESSION_TOKEN_KEY, app.session_state)
                self.assertNotIn(CHAT_HISTORY_KEY, app.session_state)
                self.assertEqual(len(app.sidebar.radio), 0)
                reset_settings_cache()


if __name__ == "__main__":
    unittest.main()
