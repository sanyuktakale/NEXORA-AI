"""Automated tests for Cycle 6 Gemini AI Chat service and Streamlit UI."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from google.genai import errors as genai_errors
from streamlit.testing.v1 import AppTest

from components.navigation import NAV_STATE_KEY
from components.pages.ai_chat import CHAT_ERROR_KEY, CHAT_HISTORY_KEY
from config.settings import PROJECT_ROOT, Settings, reset_settings_cache
from services.ai_service import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_SYSTEM_INSTRUCTION,
    AIConfigurationError,
    AIProviderError,
    AIService,
    AIValidationError,
    ChatMessage,
)


class _FakeModelsAPI:
    """Minimal fake matching `google.genai.Client.models` for deterministic tests."""

    def __init__(
        self,
        replies: list[str] | None = None,
        error: Exception | None = None,
        available_models: list[str] | None = None,
    ) -> None:
        self.calls: list[dict[str, object]] = []
        self._replies = list(replies or ["Mocked Gemini response."])
        self._error = error
        self._available_models = available_models or []

    def generate_content(self, *, model: str, contents: object, config: object) -> object:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self._error is not None:
            err = self._error
            self._error = None
            raise err
        reply_text = self._replies.pop(0) if self._replies else "Follow-up response."
        return SimpleNamespace(text=reply_text)

    def list(self) -> list[object]:
        return [
            SimpleNamespace(name=f"models/{name}", supported_actions=["generateContent"])
            for name in self._available_models
        ]


class _FakeGenAIClient:
    """Fake `google.genai.Client` wrapping `_FakeModelsAPI`."""

    def __init__(
        self,
        replies: list[str] | None = None,
        error: Exception | None = None,
        available_models: list[str] | None = None,
    ) -> None:
        self.models = _FakeModelsAPI(
            replies=replies,
            error=error,
            available_models=available_models,
        )


def _make_settings(
    *,
    gemini_api_key: str = "",
    gemini_model: str = "",
    db_path: Path | None = None,
) -> Settings:
    env: dict[str, str] = {
        "APP_ENV": "test",
        "APP_PORT": "8501",
    }
    if gemini_api_key:
        env["GEMINI_API_KEY"] = gemini_api_key
    if gemini_model:
        env["GEMINI_MODEL"] = gemini_model
    if db_path is not None:
        env["SQLITE_DB_PATH"] = str(db_path)
    with patch.dict(os.environ, env, clear=True):
        return Settings.from_env(env_file=Path("/nonexistent/.env"))


class TestAIService(unittest.TestCase):
    """Verify Cycle 6 Gemini chat configuration, history, system prompt, and errors."""

    def test_missing_api_key_raises_configuration_error(self) -> None:
        settings = _make_settings(gemini_api_key="")
        service = AIService(settings)
        self.assertFalse(service.is_configured)

        with self.assertRaises(AIConfigurationError) as ctx:
            service.send_message("Hello NEXORA")
        self.assertIn("GEMINI_API_KEY", str(ctx.exception))

    def test_valid_api_key_configuration_masks_secrets(self) -> None:
        secret = "test-only-api-key-value-999"
        settings = _make_settings(gemini_api_key=secret, gemini_model="gemini-2.5-flash")
        service = AIService(settings)

        self.assertTrue(service.is_configured)
        self.assertEqual(service.model_name, "gemini-2.5-flash")
        self.assertNotIn(secret, repr(settings))
        self.assertNotIn(secret, str(settings.safe_summary()))

    def test_empty_message_raises_validation_error(self) -> None:
        settings = _make_settings(gemini_api_key="test-key")
        service = AIService(settings, client=_FakeGenAIClient())

        for bad_prompt in ("", "   ", "\n\t"):
            with self.assertRaises(AIValidationError):
                service.send_message(bad_prompt)

    def test_send_message_and_multi_turn_history_with_system_instruction(self) -> None:
        fake_client = _FakeGenAIClient(
            replies=[
                "Python lists are ordered, mutable collections.",
                "You can append an item with `my_list.append(x)`.",
            ]
        )
        settings = _make_settings(gemini_api_key="test-key")
        service = AIService(settings, client=fake_client)

        self.assertIn("do not have access", service.system_instruction.lower())
        self.assertIn("rag", service.system_instruction.lower())

        first = service.send_message("What is a Python list?")
        self.assertEqual(first.text, "Python lists are ordered, mutable collections.")
        self.assertEqual(first.model, settings.gemini_model)

        history = [
            ChatMessage(role="user", content="What is a Python list?"),
            ChatMessage(role="assistant", content=first.text),
        ]
        second = service.send_message("How do I add an item?", history=history)
        self.assertEqual(second.text, "You can append an item with `my_list.append(x)`.")

        last_call = fake_client.models.calls[-1]
        self.assertEqual(last_call["model"], settings.gemini_model)
        contents = last_call["contents"]
        self.assertEqual(len(contents), 3)
        self.assertEqual([c.role for c in contents], ["user", "model", "user"])
        config = last_call["config"]
        self.assertEqual(config.system_instruction, DEFAULT_SYSTEM_INSTRUCTION)
        self.assertEqual(config.max_output_tokens, DEFAULT_MAX_OUTPUT_TOKENS)

    def test_api_errors_and_quota_failures_do_not_leak_secrets(self) -> None:
        secret = "secret-api-key-never-leak"
        settings = _make_settings(gemini_api_key=secret)

        quota_err = genai_errors.ClientError(
            429,
            {"error": {"message": f"Quota exceeded for key {secret}"}},
        )
        svc_quota = AIService(settings, client=_FakeGenAIClient(error=quota_err))
        with self.assertRaises(AIProviderError) as quota_ctx:
            svc_quota.send_message("Hello")
        self.assertIn("429", str(quota_ctx.exception))
        self.assertNotIn(secret, str(quota_ctx.exception))

        auth_err = genai_errors.ClientError(
            403,
            {"error": {"message": "API key invalid"}},
        )
        svc_auth = AIService(settings, client=_FakeGenAIClient(error=auth_err))
        with self.assertRaises(AIProviderError) as auth_ctx:
            svc_auth.send_message("Hello")
        self.assertIn("authentication", str(auth_ctx.exception).lower())
        self.assertNotIn(secret, str(auth_ctx.exception))

        empty_client = _FakeGenAIClient(replies=["   "])
        svc_empty = AIService(settings, client=empty_client)
        with self.assertRaises(AIProviderError):
            svc_empty.send_message("Hello")

    def test_model_not_found_falls_back_to_available_account_model(self) -> None:
        not_found = genai_errors.ClientError(
            404,
            {"error": {"message": "Model not found"}},
        )
        fake_client = _FakeGenAIClient(
            replies=["Reply from fallback model."],
            error=not_found,
            available_models=["gemini-2.0-flash"],
        )
        settings = _make_settings(
            gemini_api_key="test-key",
            gemini_model="gemini-2.5-flash",
        )
        service = AIService(settings, client=fake_client)
        result = service.send_message("Hello")

        self.assertEqual(result.text, "Reply from fallback model.")
        self.assertEqual(result.model, "gemini-2.0-flash")
        self.assertEqual(len(fake_client.models.calls), 2)


class TestAIChatStreamlitUI(unittest.TestCase):
    """Verify AI Chat page behavior in Streamlit AppTest."""

    def test_ai_chat_missing_key_disables_input_and_shows_warning(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "chat_missing_key.db"
            clean_env = {
                k: v
                for k, v in os.environ.items()
                if k not in {"GEMINI_API_KEY", "GEMINI_MODEL"}
            }
            clean_env["SQLITE_DB_PATH"] = str(db_path)

            with patch.dict(os.environ, clean_env, clear=True):
                reset_settings_cache()
                app = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
                app.session_state[NAV_STATE_KEY] = "AI Chat"
                app.run(timeout=10)

                self.assertFalse(app.exception)
                self.assertTrue(app.chat_input[0].disabled)
                self.assertTrue(
                    any("GEMINI_API_KEY" in w.value for w in app.warning)
                )
                reset_settings_cache()

    def test_ai_chat_multi_turn_and_new_conversation_and_api_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "chat_flow.db"
            fake_client = _FakeGenAIClient(
                replies=[
                    "First mocked Gemini reply.",
                    "Second mocked Gemini reply.",
                ]
            )
            env = {
                "APP_ENV": "test",
                "SQLITE_DB_PATH": str(db_path),
                "GEMINI_API_KEY": "test-key-for-ui",
            }
            with patch.dict(os.environ, env, clear=False):
                reset_settings_cache()
                with patch(
                    "services.ai_service.genai.Client",
                    return_value=fake_client,
                ):
                    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
                    app.session_state[NAV_STATE_KEY] = "AI Chat"
                    app.run(timeout=10)
                    self.assertFalse(app.exception)
                    self.assertFalse(app.chat_input[0].disabled)

                    # First message
                    app.chat_input[0].set_value("Explain RAG simply").run(timeout=10)
                    self.assertFalse(app.exception)
                    self.assertEqual(len(app.session_state[CHAT_HISTORY_KEY]), 2)
                    self.assertEqual(
                        app.session_state[CHAT_HISTORY_KEY][1]["content"],
                        "First mocked Gemini reply.",
                    )

                    # Second message preserves history
                    app.chat_input[0].set_value("Give a 1-line summary").run(timeout=10)
                    self.assertFalse(app.exception)
                    self.assertEqual(len(app.session_state[CHAT_HISTORY_KEY]), 4)

                    # New Conversation resets history
                    new_conv_btn = next(
                        b
                        for b in app.button
                        if b.key == "ai_chat_new_conversation"
                    )
                    new_conv_btn.click().run(timeout=10)
                    self.assertFalse(app.exception)
                    self.assertEqual(app.session_state[CHAT_HISTORY_KEY], [])

                    # API failure shows error without inserting fake assistant reply
                    fake_client.models._error = genai_errors.ClientError(
                        429,
                        {"error": {"message": "Quota exceeded"}},
                    )
                    app.chat_input[0].set_value("Will fail with quota error").run(
                        timeout=10
                    )
                    self.assertFalse(app.exception)
                    self.assertEqual(app.session_state[CHAT_HISTORY_KEY], [])
                    self.assertIn(CHAT_ERROR_KEY, app.session_state)
                    self.assertTrue(len(app.error) >= 1)

                reset_settings_cache()

    def test_env_is_gitignored_and_env_example_has_no_secrets(self) -> None:
        res = subprocess.run(
            ["git", "check-ignore", "-q", ".env"],
            cwd=PROJECT_ROOT,
            check=False,
        )
        self.assertEqual(res.returncode, 0)

        example_text = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
        for line in example_text.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            key, _, val = stripped.partition("=")
            self.assertEqual(
                val.strip(),
                "",
                f".env.example key '{key}' must stay an empty placeholder.",
            )


if __name__ == "__main__":
    unittest.main()
