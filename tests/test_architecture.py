"""Architecture, import-isolation, placeholder, and Streamlit AppTest suite."""

from __future__ import annotations

import importlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from components.navigation import NAV_STATE_KEY, PAGES
from components.pages.auth import AUTH_SESSION_TOKEN_KEY
from config.settings import PROJECT_ROOT, Settings, reset_settings_cache
from database.sqlite_manager import SQLiteManager
from database.vector_store import VectorStoreManager
from services.ai_service import AIService
from services.auth_service import AuthService
from services.knowledge_service import KnowledgeService
from services.speech_service import SpeechConfigurationError, SpeechService
from services.workspace_service import WorkspaceService


class TestArchitectureStructure(unittest.TestCase):
    """Verify required directories, packages, and clean imports."""

    def test_required_directories_exist(self) -> None:
        for dirname in (
            "config",
            "components",
            "components/pages",
            "services",
            "database",
            "utils",
            "tests",
            "assets",
            "data",
        ):
            self.assertTrue(
                (PROJECT_ROOT / dirname).is_dir(),
                f"Expected directory '{dirname}' to exist.",
            )

    def test_all_packages_import_cleanly(self) -> None:
        for module_name in (
            "config",
            "config.settings",
            "components",
            "components.layout",
            "components.navigation",
            "components.pages",
            "components.pages.home",
            "components.pages.ai_chat",
            "components.pages.documents",
            "components.pages.notes",
            "components.pages.ask_documents",
            "components.pages.auth",
            "components.pages.semantic_search",
            "components.pages.voice_assistant",
            "components.pages.ai_agent",
            "components.pages.ai_tools",
            "services",
            "services.agent_service",
            "services.ai_service",
            "services.ai_tools_service",
            "services.auth_service",
            "services.chunking_service",
            "services.document_service",
            "services.embedding_service",
            "services.indexing_service",
            "services.knowledge_service",
            "services.notes_service",
            "services.pdf_service",
            "services.rag_service",
            "services.retrieval_helpers",
            "services.semantic_search_service",
            "services.speech_service",
            "services.workspace_service",
            "database",
            "database.sqlite_manager",
            "database.vector_store",
            "utils",
            "utils.helpers",
        ):
            module = importlib.import_module(module_name)
            self.assertIsNotNone(module)

    def test_non_ui_packages_do_not_import_streamlit(self) -> None:
        """Ensure config, utils, database, and services remain UI-independent."""
        script = (
            "import sys; "
            "import config, utils, database, services; "
            "assert 'streamlit' not in sys.modules, 'Non-UI layer imported streamlit!'"
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            result.returncode,
            0,
            msg=f"stderr: {result.stderr}",
        )


class TestPlaceholdersAndApp(unittest.TestCase):
    """Verify future placeholders and Cycle 3 Streamlit dashboard/navigation."""

    def test_placeholders_raise_not_implemented(self) -> None:
        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "", "GNANI_API_KEY": ""},
            clear=False,
        ):
            settings = Settings.from_env(env_file=Path("/nonexistent/.env"))
            sqlite_mgr = SQLiteManager(settings.sqlite_db_path)
            vector_mgr = VectorStoreManager(settings.chroma_db_path)
            ai_svc = AIService(settings)
            knowledge_svc = KnowledgeService(vector_mgr)
            speech_svc = SpeechService(settings)
            workspace_svc = WorkspaceService(settings)

            status = workspace_svc.get_status()
            self.assertEqual(status.app_name, settings.app_name)
            self.assertEqual(sqlite_mgr.describe()["backend"], "SQLite")
            self.assertEqual(vector_mgr.describe()["backend"], "ChromaDB")
            self.assertFalse(ai_svc.is_configured)
            self.assertFalse(speech_svc.is_configured)
            self.assertEqual(ai_svc.model_name, settings.gemini_model)

            with self.assertRaises(NotImplementedError):
                vector_mgr.query("hello")
            with self.assertRaises(NotImplementedError):
                knowledge_svc.ingest_document(Path("sample.txt"))
            with self.assertRaises(NotImplementedError):
                knowledge_svc.search_knowledge("hello")
            with self.assertRaises(SpeechConfigurationError):
                speech_svc.transcribe_audio(Path("sample.wav"))

    @staticmethod
    def _create_authenticated_token(db_path: Path) -> str:
        mgr = SQLiteManager(db_path)
        mgr.initialize_database()
        auth = AuthService(mgr)
        auth.register_user("archuser", "arch@example.com", "ArchPass123!")
        return auth.login("archuser", "ArchPass123!").token

    def test_streamlit_app_renders_all_pages_without_exceptions(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "arch_nav.db"
            with patch.dict(os.environ, {"SQLITE_DB_PATH": str(db_path)}, clear=False):
                reset_settings_cache()
                token = self._create_authenticated_token(db_path)
                app = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
                app.session_state[AUTH_SESSION_TOKEN_KEY] = token
                app.run(timeout=10)
                self.assertFalse(app.exception)

                titles = [item.value for item in app.title]
                subheaders = [item.value for item in app.subheader]
                self.assertIn("NEXORA AI", titles)
                self.assertIn("Your Personal AI Knowledge Workspace", subheaders)
                self.assertEqual(tuple(app.sidebar.radio[0].options), PAGES)
                self.assertEqual(app.session_state[NAV_STATE_KEY], "Home")
                captions = [item.value for item in app.caption]
                self.assertTrue(
                    any("Active Workspace:" in text for text in captions),
                    "Expected Home dashboard to display persisted SQLite workspace info.",
                )

                # Verify sidebar navigation renders every section cleanly once signed in.
                for page_name in PAGES[1:] + ("Home",):
                    app.sidebar.radio[0].set_value(page_name).run(timeout=10)
                    self.assertFalse(app.exception)
                    self.assertEqual(app.session_state[NAV_STATE_KEY], page_name)
                reset_settings_cache()

    def test_home_quick_navigation_updates_active_page(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "arch_quick.db"
            with patch.dict(os.environ, {"SQLITE_DB_PATH": str(db_path)}, clear=False):
                reset_settings_cache()
                token = self._create_authenticated_token(db_path)
                app = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
                app.session_state[AUTH_SESSION_TOKEN_KEY] = token
                app.run(timeout=10)
                self.assertFalse(app.exception)

                quick_btn = next(
                    btn for btn in app.button if btn.key == "home_quick_AI Chat"
                )
                quick_btn.click().run(timeout=10)
                self.assertFalse(app.exception)
                self.assertEqual(app.session_state[NAV_STATE_KEY], "AI Chat")
                reset_settings_cache()

    def test_invalid_navigation_session_state_falls_back_to_home(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "arch_invalid.db"
            with patch.dict(os.environ, {"SQLITE_DB_PATH": str(db_path)}, clear=False):
                reset_settings_cache()
                token = self._create_authenticated_token(db_path)
                app = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
                app.session_state[AUTH_SESSION_TOKEN_KEY] = token
                app.session_state[NAV_STATE_KEY] = "Invalid Page Name"
                app.run(timeout=10)
                self.assertFalse(app.exception)
                self.assertEqual(app.session_state[NAV_STATE_KEY], "Home")
                reset_settings_cache()


if __name__ == "__main__":
    unittest.main()
