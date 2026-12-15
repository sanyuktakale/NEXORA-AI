"""Unit tests for centralized configuration and environment helpers."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from config.settings import PROJECT_ROOT, Settings, get_settings, reset_settings_cache
from utils.helpers import mask_secret, parse_bool, parse_port


class TestHelpers(unittest.TestCase):
    """Verify safe parsing and masking utilities."""

    def test_parse_port_handles_valid_and_invalid_values(self) -> None:
        self.assertEqual(parse_port("8502"), 8502)
        self.assertEqual(parse_port("  9000 "), 9000)
        self.assertEqual(parse_port("", default=8501), 8501)
        self.assertEqual(parse_port(None, default=8501), 8501)
        self.assertEqual(parse_port("not-a-port", default=8501), 8501)
        self.assertEqual(parse_port("70000", default=8501), 8501)
        self.assertEqual(parse_port("0", default=8501), 8501)

    def test_parse_bool_handles_standard_truthy_and_falsy_strings(self) -> None:
        self.assertTrue(parse_bool("true"))
        self.assertTrue(parse_bool("YES"))
        self.assertFalse(parse_bool("false", default=True))
        self.assertFalse(parse_bool("0", default=True))
        self.assertTrue(parse_bool("invalid", default=True))

    def test_mask_secret_never_exposes_secret_text(self) -> None:
        secret = "super-secret-token-123"
        masked = mask_secret(secret)
        self.assertEqual(masked, "Configured")
        self.assertNotIn("super-secret", masked)
        self.assertEqual(mask_secret(""), "Not configured")
        self.assertEqual(mask_secret(None), "Not configured")


class TestSettings(unittest.TestCase):
    """Verify environment variable loading and secret protection."""

    def setUp(self) -> None:
        reset_settings_cache()

    def tearDown(self) -> None:
        reset_settings_cache()

    def test_defaults_when_env_missing(self) -> None:
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k
            not in {
                "APP_NAME",
                "APP_ENV",
                "APP_PORT",
                "GEMINI_API_KEY",
                "GNANI_API_KEY",
                "CHROMA_DB_PATH",
                "SQLITE_DB_PATH",
                "EMBEDDING_MODEL",
                "CHUNK_SIZE",
                "CHUNK_OVERLAP",
                "RAG_TOP_K",
                "SEARCH_TOP_K",
            }
        }
        with patch.dict(os.environ, clean_env, clear=True):
            settings = Settings.from_env(env_file=Path("/nonexistent/.env"))

        self.assertEqual(settings.app_name, "NEXORA AI")
        self.assertEqual(settings.app_env, "development")
        self.assertEqual(settings.app_port, 8501)
        self.assertEqual(settings.embedding_model, "all-MiniLM-L6-v2")
        self.assertEqual(settings.chunk_size, 800)
        self.assertEqual(settings.chunk_overlap, 150)
        self.assertEqual(settings.rag_top_k, 5)
        self.assertEqual(settings.search_top_k, 5)
        self.assertEqual(settings.data_dir, PROJECT_ROOT / "data")
        self.assertEqual(settings.assets_dir, PROJECT_ROOT / "assets")
        self.assertFalse(settings.has_gemini_key)
        self.assertFalse(settings.has_gnani_key)

    def test_reads_env_and_masks_secrets(self) -> None:
        fake_gemini = "test-gemini-placeholder-value"
        fake_gnani = "test-gnani-placeholder-value"
        with patch.dict(
            os.environ,
            {
                "APP_ENV": "staging",
                "APP_PORT": "8600",
                "GEMINI_API_KEY": fake_gemini,
                "GNANI_API_KEY": fake_gnani,
                "CHROMA_DB_PATH": "chroma_db",
            },
            clear=False,
        ):
            settings = Settings.from_env(env_file=Path("/nonexistent/.env"))

        self.assertEqual(settings.app_env, "staging")
        self.assertEqual(settings.app_port, 8600)
        self.assertTrue(settings.has_gemini_key)
        self.assertTrue(settings.has_gnani_key)
        self.assertEqual(settings.chroma_db_path, (PROJECT_ROOT / "chroma_db").resolve())

        summary = settings.safe_summary()
        self.assertEqual(summary["gemini_api_key"], "Configured")
        self.assertEqual(summary["gnani_api_key"], "Configured")
        self.assertNotIn(fake_gemini, repr(settings))
        self.assertNotIn(fake_gnani, repr(settings))

    def test_loads_from_temp_dotenv_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            env_path = Path(tmpdir) / ".env"
            env_path.write_text("APP_ENV=local\nAPP_PORT=8510\n", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                settings = Settings.from_env(env_file=env_path)
            self.assertEqual(settings.app_env, "local")
            self.assertEqual(settings.app_port, 8510)

    def test_get_settings_returns_cached_instance(self) -> None:
        first = get_settings()
        second = get_settings()
        self.assertIs(first, second)


if __name__ == "__main__":
    unittest.main()
