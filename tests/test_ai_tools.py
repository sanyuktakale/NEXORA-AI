"""Automated tests for Cycle 12 AI Productivity Tools service and Streamlit UI."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from google.genai import errors as genai_errors
from streamlit.testing.v1 import AppTest

from components.navigation import NAV_STATE_KEY
from components.pages.auth import AUTH_SESSION_TOKEN_KEY
from components.pages.ai_tools import (
    _edit_state_key,
    _error_state_key,
    _result_state_key,
)
from config.settings import PROJECT_ROOT, Settings, reset_settings_cache
from database.sqlite_manager import SQLiteManager
from services.ai_service import (
    AIConfigurationError,
    AIProviderError,
    AIService,
)
from services.auth_service import AuthService
from services.ai_tools_service import (
    AI_TOOL_KEYS,
    AI_TOOL_SPECS,
    MAX_SHORT_OPTION_CHARS,
    MAX_TOOL_INPUT_CHARS,
    AIToolsService,
    AIToolValidationError,
)


class _FakeModelsAPI:
    """Fake `google.genai.Client.models` capturing single-turn tool calls."""

    def __init__(
        self,
        replies: list[str] | None = None,
        error: Exception | None = None,
        errors: list[Exception] | None = None,
        available_models: list[str] | None = None,
    ) -> None:
        self.calls: list[dict[str, object]] = []
        self._replies = list(replies or [])
        self._errors = list(errors or ([error] if error is not None else []))
        self._available_models = available_models or []

    def generate_content(self, *, model: str, contents: object, config: object) -> object:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self._errors:
            raise self._errors.pop(0)
        text = self._replies.pop(0) if self._replies else "Generated productivity draft."
        return SimpleNamespace(text=text)

    def list(self) -> list[object]:
        return [
            SimpleNamespace(name=f"models/{name}", supported_actions=["generateContent"])
            for name in self._available_models
        ]


class _FakeGenAIClient:
    """Fake `google.genai.Client` passed into `AIService`."""

    def __init__(
        self,
        replies: list[str] | None = None,
        error: Exception | None = None,
        errors: list[Exception] | None = None,
        available_models: list[str] | None = None,
    ) -> None:
        self.models = _FakeModelsAPI(
            replies=replies,
            error=error,
            errors=errors,
            available_models=available_models,
        )


def _make_settings(
    *,
    gemini_api_key: str = "fake-gemini-key-only-for-tests",
    gemini_model: str = "gemini-2.5-flash",
) -> Settings:
    env: dict[str, str] = {"APP_ENV": "test", "APP_PORT": "8501"}
    if gemini_api_key:
        env["GEMINI_API_KEY"] = gemini_api_key
    if gemini_model:
        env["GEMINI_MODEL"] = gemini_model
    with patch.dict(os.environ, env, clear=True):
        return Settings.from_env(env_file=Path("/nonexistent/.env"))


class TestAIToolsService(unittest.TestCase):
    """Unit tests for prompt construction, validation, and shared Gemini calls."""

    def test_ai_tools_service_does_not_import_streamlit(self) -> None:
        script = (
            "import sys; "
            "from services import ai_tools_service; "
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

    def test_all_six_tools_registered_with_distinct_prompts_and_honesty_rule(self) -> None:
        expected_keys = (
            "text_summarizer",
            "email_generator",
            "grammar_improver",
            "action_item_extractor",
            "meeting_notes_generator",
            "content_rewriter",
        )
        self.assertEqual(AI_TOOL_KEYS, expected_keys)
        specs = AIToolsService.list_tools()
        self.assertEqual(len(specs), 6)

        system_instructions = {spec.system_instruction for spec in specs}
        prompt_templates = {spec.prompt_template for spec in specs}
        self.assertEqual(len(system_instructions), 6)
        self.assertEqual(len(prompt_templates), 6)

        for spec in specs:
            self.assertIn("not invent", spec.system_instruction.lower())
            self.assertIn("verified", spec.system_instruction.lower())
            self.assertIn("<user_input>", spec.prompt_template)

    def test_prompt_construction_for_all_six_tools_and_brace_safety(self) -> None:
        service = AIToolsService(AIService(_make_settings()))
        brace_text = "JSON payload {'owner': 'Sanyukta', 'hours': 4} should not break formatting."

        summarizer = service.build_prompt(
            "text_summarizer",
            brace_text,
            options={"summary_format": "Executive Paragraph", "summary_length": "Brief"},
        )
        self.assertIn("Executive Paragraph", summarizer.user_prompt)
        self.assertIn("Brief", summarizer.user_prompt)
        self.assertIn(brace_text, summarizer.user_prompt)
        self.assertEqual(summarizer.system_instruction, AI_TOOL_SPECS["text_summarizer"].system_instruction)

        email = service.build_prompt(
            "email_generator",
            "Request feedback on Cycle 12 architecture draft.",
            options={
                "recipient": "Engineering Reviewer",
                "tone": "Formal",
                "subject_hint": "Cycle 12 Review",
            },
        )
        self.assertIn("Engineering Reviewer", email.user_prompt)
        self.assertIn("Formal", email.user_prompt)
        self.assertIn("Cycle 12 Review", email.user_prompt)

        grammar = service.build_prompt(
            "grammar_improver",
            "Their going to submits the patch today.",
            options={"focus": "Make Concise", "include_notes": False},
        )
        self.assertIn("Make Concise", grammar.user_prompt)
        self.assertIn("No, return only the improved text", grammar.user_prompt)

        actions = service.build_prompt(
            "action_item_extractor",
            "Ravi will deploy staging by Friday; Sanyukta will run regression tests.",
            options={"output_style": "Owner & Deadline Table"},
        )
        self.assertIn("Owner & Deadline Table", actions.user_prompt)

        meeting = service.build_prompt(
            "meeting_notes_generator",
            "Discussed database indexes and agreed to freeze API schema.",
            options={"meeting_title": "Weekly Sync", "note_style": "Executive Brief"},
        )
        self.assertIn("Weekly Sync", meeting.user_prompt)
        self.assertIn("Executive Brief", meeting.user_prompt)

        rewriter = service.build_prompt(
            "content_rewriter",
            "Latency decreased by 35% after caching queries.",
            options={
                "target_tone": "Simple & Beginner-Friendly",
                "target_format": "Bullet List",
            },
        )
        self.assertIn("Simple & Beginner-Friendly", rewriter.user_prompt)
        self.assertIn("Bullet List", rewriter.user_prompt)

    def test_input_validation_rejects_empty_oversized_and_invalid_inputs(self) -> None:
        service = AIToolsService(AIService(_make_settings()))

        for bad_input in ("", "   \n\t  ", None):
            with self.assertRaises(AIToolValidationError):
                service.run_tool("text_summarizer", bad_input)  # type: ignore[arg-type]

        too_long = "a" * (MAX_TOOL_INPUT_CHARS + 1)
        with self.assertRaises(AIToolValidationError) as ctx_long:
            service.run_tool("text_summarizer", too_long)
        self.assertIn("12,000", str(ctx_long.exception))

        # Exact limit passes validation.
        boundary = service.build_prompt("text_summarizer", "b" * MAX_TOOL_INPUT_CHARS)
        self.assertEqual(boundary.input_char_count, MAX_TOOL_INPUT_CHARS)

        with self.assertRaises(AIToolValidationError):
            service.build_prompt("unknown_tool", "Valid sample text.")

        with self.assertRaises(AIToolValidationError):
            service.build_prompt(
                "text_summarizer",
                "Valid sample text.",
                options={"summary_format": "XML Table"},
            )

        with self.assertRaises(AIToolValidationError):
            service.build_prompt(
                "email_generator",
                "Valid sample text.",
                options={"recipient": "x" * (MAX_SHORT_OPTION_CHARS + 1)},
            )

        with self.assertRaises(AIToolValidationError):
            service.build_prompt(
                "grammar_improver",
                "Valid sample text.",
                options={"include_notes": "yes"},
            )

    def test_run_tool_reuses_shared_gemini_client_for_all_six_tools(self) -> None:
        fake_client = _FakeGenAIClient(
            replies=[
                "Summary reply",
                "Subject: Update\n\nHi team,",
                "### Improved Text\nClean sentence.",
                "- [ ] Task 1 — [Unassigned]",
                "## Overview\nSynced on Cycle 12.",
                "Simplified rewrite.",
            ]
        )
        shared_ai = AIService(_make_settings(), client=fake_client)
        tools_service = AIToolsService(shared_ai)

        for key in AI_TOOL_KEYS:
            result = tools_service.run_tool(key, "Sample input content for tool testing.")
            self.assertEqual(result.tool_key, key)
            self.assertEqual(result.model, "gemini-2.5-flash")
            self.assertIn("not externally verified", result.disclaimer.lower())

        self.assertEqual(len(fake_client.models.calls), 6)
        for key, call in zip(AI_TOOL_KEYS, fake_client.models.calls):
            config = call["config"]
            self.assertEqual(
                getattr(config, "system_instruction"),
                AI_TOOL_SPECS[key].system_instruction,
            )

    def test_error_handling_missing_key_quota_timeout_model_and_network(self) -> None:
        secret = "super-secret-gemini-value-123"
        missing_svc = AIToolsService(AIService(_make_settings(gemini_api_key="")))
        with self.assertRaises(AIConfigurationError):
            missing_svc.run_tool("text_summarizer", "Summarize this paragraph.")

        quota_client = _FakeGenAIClient(
            error=genai_errors.APIError(429, {"error": {"message": "Quota exceeded"}}, None)
        )
        quota_svc = AIToolsService(
            AIService(_make_settings(gemini_api_key=secret), client=quota_client)
        )
        with self.assertRaises(AIProviderError) as ctx_quota:
            quota_svc.run_tool("text_summarizer", "Summarize this paragraph.")
        self.assertIn("429", str(ctx_quota.exception))
        self.assertNotIn(secret, str(ctx_quota.exception))

        timeout_client = _FakeGenAIClient(error=TimeoutError("request timed out"))
        timeout_svc = AIToolsService(
            AIService(_make_settings(gemini_api_key=secret), client=timeout_client)
        )
        with self.assertRaises(AIProviderError) as ctx_timeout:
            timeout_svc.run_tool("email_generator", "Send schedule update.")
        self.assertIn("unable to connect", str(ctx_timeout.exception).lower())
        self.assertNotIn(secret, str(ctx_timeout.exception))

        not_found_client = _FakeGenAIClient(
            error=genai_errors.APIError(404, {"error": {"message": "Not found"}}, None),
            available_models=[],
        )
        model_svc = AIToolsService(
            AIService(_make_settings(gemini_api_key=secret), client=not_found_client)
        )
        with self.assertRaises(AIProviderError) as ctx_404:
            model_svc.run_tool("content_rewriter", "Rewrite this sentence cleanly.")
        self.assertIn("GEMINI_MODEL", str(ctx_404.exception))


class TestAIToolsStreamlitUI(unittest.TestCase):
    """Streamlit AppTest verification for AI Tools forms, editing, copying, and errors."""

    @staticmethod
    def _isolated_env(tmpdir: str, *, gemini_key: str = "fake-gemini-key") -> dict[str, str]:
        tmp = Path(tmpdir)
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in {"GEMINI_API_KEY", "GNANI_API_KEY", "SQLITE_DB_PATH", "CHROMA_DB_PATH"}
        }
        env["SQLITE_DB_PATH"] = str(tmp / "ai_tools_test.db")
        env["CHROMA_DB_PATH"] = str(tmp / "ai_tools_chroma")
        if gemini_key:
            env["GEMINI_API_KEY"] = gemini_key
        return env

    @staticmethod
    def _auth_token(env: dict[str, str]) -> str:
        mgr = SQLiteManager(Path(env["SQLITE_DB_PATH"]))
        mgr.initialize_database()
        auth = AuthService(mgr)
        auth.register_user("toolsuser", "tools@example.com", "ToolsPass123!")
        return auth.login("toolsuser", "ToolsPass123!").token

    def test_missing_api_key_displays_warning_and_disables_all_tool_buttons(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            env = self._isolated_env(tmpdir, gemini_key="")
            with patch.dict(os.environ, env, clear=True), patch("config.settings.load_dotenv"):
                reset_settings_cache()
                token = self._auth_token(env)
                at = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
                at.session_state[AUTH_SESSION_TOKEN_KEY] = token
                at.session_state[NAV_STATE_KEY] = "AI Tools"
                at.run(timeout=10)
                self.assertFalse(at.exception)
                warnings = "\n".join(w.value for w in at.warning)
                self.assertIn("GEMINI_API_KEY", warnings)

                for key in AI_TOOL_KEYS:
                    input_box = next(
                        ta for ta in at.text_area if ta.key == f"tool_input_{key}"
                    )
                    self.assertIsNotNone(input_box)
                    submit_btn = next(
                        btn
                        for btn in at.button
                        if AI_TOOL_SPECS[key].name in btn.label
                    )
                    self.assertTrue(submit_btn.disabled)
                reset_settings_cache()

    def test_all_tools_run_and_support_editing_copy_and_reset(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            env = self._isolated_env(tmpdir)
            calls: list[dict[str, object]] = []

            def fake_generate_content(
                _self: object,
                _client: object,
                model_name: str,
                contents: object,
                config: object,
            ) -> object:
                prompt_text = contents[0].parts[0].text  # type: ignore[index]
                calls.append(
                    {
                        "model": model_name,
                        "prompt": prompt_text,
                        "system": getattr(config, "system_instruction", ""),
                    }
                )
                return SimpleNamespace(text=f"Gemini output #{len(calls)}")

            with (
                patch.dict(os.environ, env, clear=True),
                patch("config.settings.load_dotenv"),
                patch(
                    "services.ai_service.AIService._call_generate_content",
                    new=fake_generate_content,
                ),
            ):
                reset_settings_cache()
                token = self._auth_token(env)
                at = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
                at.session_state[AUTH_SESSION_TOKEN_KEY] = token
                at.session_state[NAV_STATE_KEY] = "AI Tools"
                at.run(timeout=10)
                self.assertFalse(at.exception)

                for idx, key in enumerate(AI_TOOL_KEYS, start=1):
                    input_box = next(
                        ta for ta in at.text_area if ta.key == f"tool_input_{key}"
                    )
                    input_box.set_value(f"Sample input text for {key}.")
                    submit_btn = next(
                        btn
                        for btn in at.button
                        if btn.label == f"Generate {AI_TOOL_SPECS[key].name} Output"
                    )
                    submit_btn.click().run(timeout=10)
                    self.assertFalse(at.exception)
                    self.assertEqual(len(at.error), 0)
                    self.assertEqual(len(calls), idx)
                    self.assertIn(
                        f"Gemini output #{idx}",
                        at.session_state[_result_state_key(key)].output_text,
                    )

                # User edits the Text Summarizer draft; copy code block updates cleanly.
                edit_box = next(
                    ta
                    for ta in at.text_area
                    if ta.key == _edit_state_key("text_summarizer")
                )
                edit_box.set_value("Edited summary ready to copy.").run(timeout=10)
                self.assertFalse(at.exception)
                self.assertTrue(
                    any(
                        c.value == "Edited summary ready to copy."
                        for c in at.code
                    )
                )

                # Reset edits restores original Gemini output.
                reset_btn = next(
                    b for b in at.button if b.key == "tool_reset_text_summarizer"
                )
                reset_btn.click().run(timeout=10)
                edit_box = next(
                    ta
                    for ta in at.text_area
                    if ta.key == _edit_state_key("text_summarizer")
                )
                self.assertEqual(edit_box.value, "Gemini output #1")

                # Clear result removes saved output & edit box.
                clear_btn = next(
                    b for b in at.button if b.key == "tool_clear_text_summarizer"
                )
                clear_btn.click().run(timeout=10)
                self.assertNotIn(_result_state_key("text_summarizer"), at.session_state)
                self.assertNotIn(_edit_state_key("text_summarizer"), at.session_state)
                reset_settings_cache()

    def test_empty_and_over_limit_input_show_validation_error_without_api_call(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            env = self._isolated_env(tmpdir)
            calls: list[object] = []

            def unexpected_api_call(*_args: object, **_kwargs: object) -> object:
                calls.append(_args)
                return SimpleNamespace(text="Should not happen")

            with (
                patch.dict(os.environ, env, clear=True),
                patch("config.settings.load_dotenv"),
                patch(
                    "services.ai_service.AIService._call_generate_content",
                    new=unexpected_api_call,
                ),
            ):
                reset_settings_cache()
                token = self._auth_token(env)
                at = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
                at.session_state[AUTH_SESSION_TOKEN_KEY] = token
                at.session_state[NAV_STATE_KEY] = "AI Tools"
                at.run(timeout=10)

                # Submit empty/whitespace input
                input_box = next(
                    ta for ta in at.text_area if ta.key == "tool_input_email_generator"
                )
                input_box.set_value("   \n  ")
                submit_btn = next(
                    btn
                    for btn in at.button
                    if btn.label == "Generate Email Generator Output"
                )
                submit_btn.click().run(timeout=10)
                self.assertEqual(len(calls), 0)
                self.assertEqual(len(at.error), 1)
                self.assertIn("Please enter text", at.error[0].value)

                # Submit excessively long input (> 12,000 chars)
                input_box = next(
                    ta for ta in at.text_area if ta.key == "tool_input_email_generator"
                )
                input_box.set_value("z" * (MAX_TOOL_INPUT_CHARS + 5))
                submit_btn = next(
                    btn
                    for btn in at.button
                    if btn.label == "Generate Email Generator Output"
                )
                submit_btn.click().run(timeout=10)
                self.assertEqual(len(calls), 0)
                self.assertEqual(len(at.error), 1)
                self.assertIn("12,000", at.error[0].value)
                reset_settings_cache()

    def test_api_failure_clears_previous_result_and_renders_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            env = self._isolated_env(tmpdir)
            should_fail = [False]

            def fake_generate(
                _self: object,
                _client: object,
                _model_name: str,
                _contents: object,
                _config: object,
            ) -> object:
                if should_fail[0]:
                    raise genai_errors.APIError(
                        429, {"error": {"message": "Quota exceeded"}}, None
                    )
                return SimpleNamespace(text="First valid summary output.")

            with (
                patch.dict(os.environ, env, clear=True),
                patch("config.settings.load_dotenv"),
                patch(
                    "services.ai_service.AIService._call_generate_content",
                    new=fake_generate,
                ),
            ):
                reset_settings_cache()
                token = self._auth_token(env)
                at = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
                at.session_state[AUTH_SESSION_TOKEN_KEY] = token
                at.session_state[NAV_STATE_KEY] = "AI Tools"
                at.run(timeout=10)

                input_box = next(
                    ta for ta in at.text_area if ta.key == "tool_input_text_summarizer"
                )
                input_box.set_value("First text to summarize.")
                submit_btn = next(
                    btn
                    for btn in at.button
                    if btn.label == "Generate Text Summarizer Output"
                )
                submit_btn.click().run(timeout=10)
                self.assertIn(_result_state_key("text_summarizer"), at.session_state)
                self.assertEqual(len(at.error), 0)

                # Second run fails with 429 quota error: stale output must disappear.
                should_fail[0] = True
                input_box = next(
                    ta for ta in at.text_area if ta.key == "tool_input_text_summarizer"
                )
                input_box.set_value("Second text triggering quota failure.")
                submit_btn = next(
                    btn
                    for btn in at.button
                    if btn.label == "Generate Text Summarizer Output"
                )
                submit_btn.click().run(timeout=10)

                self.assertNotIn(_result_state_key("text_summarizer"), at.session_state)
                self.assertNotIn(_edit_state_key("text_summarizer"), at.session_state)
                self.assertIn(_error_state_key("text_summarizer"), at.session_state)
                self.assertEqual(len(at.error), 1)
                self.assertIn("429", at.error[0].value)
                reset_settings_cache()


if __name__ == "__main__":
    unittest.main()
