"""Architecture, import-isolation, placeholder, and Streamlit AppTest suite."""

from __future__ import annotations

import importlib
from pathlib import Path
import subprocess
import sys
import unittest

from streamlit.testing.v1 import AppTest

from config.settings import PROJECT_ROOT, Settings
from database.sqlite_manager import SQLiteManager
from database.vector_store import VectorStoreManager
from services.ai_service import AIService
from services.knowledge_service import KnowledgeService
from services.speech_service import SpeechService
from services.workspace_service import WorkspaceService


class TestArchitectureStructure(unittest.TestCase):
    """Verify required directories, packages, and clean imports."""

    def test_required_directories_exist(self) -> None:
        for dirname in (
            "config",
            "components",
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
            "services",
            "services.ai_service",
            "services.knowledge_service",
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
    """Verify future placeholders and Streamlit app startup."""

    def test_placeholders_raise_not_implemented(self) -> None:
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

        with self.assertRaises(NotImplementedError):
            sqlite_mgr.connect()
        with self.assertRaises(NotImplementedError):
            vector_mgr.query("hello")
        with self.assertRaises(NotImplementedError):
            ai_svc.generate_response("hello")
        with self.assertRaises(NotImplementedError):
            knowledge_svc.ingest_document(Path("sample.txt"))
        with self.assertRaises(NotImplementedError):
            knowledge_svc.search_knowledge("hello")
        with self.assertRaises(NotImplementedError):
            speech_svc.transcribe_audio(Path("sample.wav"))

    def test_streamlit_app_renders_all_pages_without_exceptions(self) -> None:
        app = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run(timeout=10)
        self.assertFalse(app.exception)
        titles = [item.value for item in app.title]
        subheaders = [item.value for item in app.subheader]
        self.assertIn("NEXORA AI", titles)
        self.assertIn("Your Personal AI Knowledge Workspace", subheaders)
        self.assertTrue(len(app.info) >= 1)

        # Verify sidebar navigation switches across Cycle 2 pages cleanly.
        for page_name in ("Architecture", "Environment Status", "Overview"):
            app.sidebar.radio[0].set_value(page_name).run(timeout=10)
            self.assertFalse(app.exception)


if __name__ == "__main__":
    unittest.main()
