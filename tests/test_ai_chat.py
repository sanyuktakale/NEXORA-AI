"""Automated tests for Cycle 6 Gemini AI Chat service and Streamlit UI."""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zoneinfo import ZoneInfo

from google.genai import errors as genai_errors
from streamlit.testing.v1 import AppTest

from components.navigation import NAV_STATE_KEY
from components.pages.ai_chat import (
    CHAT_ERROR_KEY,
    CHAT_HISTORY_KEY,
    CHAT_VERIFIED_MODEL_KEY,
)
from config.settings import PROJECT_ROOT, Settings, reset_settings_cache
from services.ai_service import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_REQUEST_TIMEOUT_MS,
    DEFAULT_RETRY_ATTEMPTS,
    DEFAULT_SYSTEM_INSTRUCTION,
    MAX_HISTORY_MESSAGES,
    MAX_INPUT_CHARS,
from components.pages.ai_chat import CHAT_ERROR_KEY, CHAT_HISTORY_KEY
from config.settings import PROJECT_ROOT, Settings, reset_settings_cache
from services.ai_service import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_SYSTEM_INSTRUCTION,
    MAX_HISTORY_MESSAGES,
    AIConfigurationError,
    AIProviderError,
    AIService,
    AIValidationError,
    ChatMessage,
    try_answer_date_query,
)
from utils.helpers import (
    APP_TIMEZONE_NAME,
    get_current_date_context,
    get_current_datetime,
)


class _FakeModelsAPI:
    """Minimal fake matching `google.genai.Client.models` for deterministic tests."""

    def __init__(
        self,
        replies: list[str] | None = None,
        error: Exception | None = None,
        errors: list[Exception] | None = None,
        available_models: list[str] | None = None,
    ) -> None:
        self.calls: list[dict[str, object]] = []
        self._replies = list(replies or ["Mocked Gemini response."])
        self._errors: list[Exception] = list(errors or ([error] if error is not None else []))
        self._available_models = available_models or []

    def generate_content(self, *, model: str, contents: object, config: object) -> object:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self._errors:
            raise self._errors.pop(0)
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
        self.assertIn(DEFAULT_SYSTEM_INSTRUCTION, config.system_instruction)
        self.assertIn("Timezone: Asia/Kolkata", config.system_instruction)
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
            available_models=[
                "gemini-2.5-flash-preview-tts",
                "gemini-3-pro-image",
                "gemini-3.5-flash-lite",
            ],
        )
        settings = _make_settings(
            gemini_api_key="test-key",
            gemini_model="gemini-2.5-flash",
        )
        service = AIService(settings, client=fake_client)
        result = service.send_message("Hello")

        self.assertEqual(result.text, "Reply from fallback model.")
        self.assertEqual(result.model, "gemini-3.5-flash-lite")
        self.assertEqual(len(fake_client.models.calls), 2)

        # Fallback model should be cached so the next turn does not trigger another 404.
        second = service.send_message("Second question")
        self.assertEqual(second.model, "gemini-3.5-flash-lite")
        self.assertEqual(len(fake_client.models.calls), 3)
        self.assertEqual(fake_client.models.calls[-1]["model"], "gemini-3.5-flash-lite")

    def test_long_prompt_exceeding_limit_raises_validation_error(self) -> None:
        fake_client = _FakeGenAIClient(replies=["Should not be called"])
        settings = _make_settings(gemini_api_key="test-key")
        service = AIService(settings, client=fake_client)

        too_long = "x" * (MAX_INPUT_CHARS + 1)
        with self.assertRaises(AIValidationError) as ctx:
            service.send_message(too_long)
        self.assertIn(str(MAX_INPUT_CHARS), str(ctx.exception))
        self.assertEqual(len(fake_client.models.calls), 0)

    def test_client_initialization_configures_timeout_and_retry_options(self) -> None:
        settings = _make_settings(gemini_api_key="test-key")
        service = AIService(settings)
        with patch("services.ai_service.genai.Client") as mock_client_cls:
            service._get_client()
            mock_client_cls.assert_called_once()
            kwargs = mock_client_cls.call_args.kwargs
            self.assertEqual(kwargs["api_key"], "test-key")
            http_opts = kwargs["http_options"]
            self.assertEqual(http_opts.timeout, DEFAULT_REQUEST_TIMEOUT_MS)
            self.assertEqual(http_opts.retry_options.attempts, DEFAULT_RETRY_ATTEMPTS)

    def test_5xx_server_error_and_max_tokens_and_safety_filter_handling(self) -> None:
        settings = _make_settings(gemini_api_key="test-key")
        server_err = genai_errors.ServerError(
            503,
            {"error": {"message": "Service unavailable"}},
        )
        svc_5xx = AIService(settings, client=_FakeGenAIClient(error=server_err))
        with self.assertRaises(AIProviderError) as ctx_5xx:
            svc_5xx.send_message("Hello")
        self.assertIn("503", str(ctx_5xx.exception))

        class _TruncatedModels(_FakeModelsAPI):
            def generate_content(self, *, model: str, contents: object, config: object) -> object:
                self.calls.append({"model": model, "contents": contents, "config": config})
                return SimpleNamespace(
                    text="Partial code...",
                    candidates=[SimpleNamespace(finish_reason="MAX_TOKENS")],
                    usage_metadata=SimpleNamespace(total_token_count=2048),
                )

        trunc_client = SimpleNamespace(models=_TruncatedModels())
        svc_trunc = AIService(settings, client=trunc_client)
        trunc_resp = svc_trunc.send_message("Explain OOP in full")
        self.assertTrue(trunc_resp.truncated)
        self.assertEqual(trunc_resp.total_tokens, 2048)

        class _BlockedModels(_FakeModelsAPI):
            def generate_content(self, *, model: str, contents: object, config: object) -> object:
                return SimpleNamespace(
                    text="",
                    candidates=[],
                    prompt_feedback=SimpleNamespace(block_reason="SAFETY"),
                )

        svc_blocked = AIService(settings, client=SimpleNamespace(models=_BlockedModels()))
        with self.assertRaises(AIProviderError) as ctx_blocked:
            svc_blocked.send_message("Blocked prompt")
        self.assertIn("safety", str(ctx_blocked.exception).lower())

    def test_review_prompt_scenarios_reach_gemini_and_preserve_quality_rules(self) -> None:
        review_prompts = (
            "What is Python?",
            "Explain Object-Oriented Programming in Python with examples.",
            "Write a Python program to check whether a number is prime.",
            "Compare Python and Java for AI development.",
            "Who invented the programming language XYZ in 2026?",
        )
        fake_client = _FakeGenAIClient(
            replies=[f"Structured response {i}" for i in range(len(review_prompts))]
        )
        settings = _make_settings(gemini_api_key="test-key")
        service = AIService(settings, client=fake_client)

        for prompt_text in review_prompts:
            self.assertIsNone(try_answer_date_query(prompt_text))
            resp = service.send_message(prompt_text)
            self.assertTrue(resp.from_api)

        self.assertEqual(len(fake_client.models.calls), len(review_prompts))
        sys_instr = fake_client.models.calls[0]["config"].system_instruction.lower()
        self.assertIn("bytecode", sys_instr)
        self.assertIn("never invent", sys_instr)
        self.assertIn("do not have access", sys_instr)


class TestDateContextAndQueries(unittest.TestCase):
    """Verify real-time Asia/Kolkata date awareness and deterministic date queries."""

    def test_01_current_datetime_uses_asia_kolkata_timezone(self) -> None:
        current = get_current_datetime()
        self.assertEqual(current.tzinfo, ZoneInfo("Asia/Kolkata"))
        self.assertEqual(APP_TIMEZONE_NAME, "Asia/Kolkata")
        context = get_current_date_context()
        self.assertIn("Timezone: Asia/Kolkata", context)

    def test_02_date_context_formatting_is_human_readable(self) -> None:
        fixed = datetime(2026, 12, 14, 16, 15, tzinfo=ZoneInfo("Asia/Kolkata"))
        context = get_current_date_context(now=fixed)
        self.assertIn("Current date: 14 December 2026", context)
        self.assertIn("Current day: Monday", context)
        self.assertIn("Current time: 04:15 PM", context)
        self.assertIn("Timezone: Asia/Kolkata (India Standard Time)", context)

    def test_03_date_context_is_refreshed_for_each_request(self) -> None:
        fake_client = _FakeGenAIClient(replies=["Reply 1", "Reply 2"])
        settings = _make_settings(gemini_api_key="test-key")
        service = AIService(settings, client=fake_client)

        t1 = datetime(2026, 12, 14, 9, 5, tzinfo=ZoneInfo("Asia/Kolkata"))
        t2 = datetime(2026, 12, 15, 21, 30, tzinfo=ZoneInfo("Asia/Kolkata"))

        with patch("utils.helpers.datetime") as mock_dt:
            mock_dt.now.side_effect = [t1, t2]
            service.send_message("Explain Python lists")
            service.send_message("Explain Python dicts")

        self.assertEqual(len(fake_client.models.calls), 2)
        instr_1 = fake_client.models.calls[0]["config"].system_instruction
        instr_2 = fake_client.models.calls[1]["config"].system_instruction
        self.assertIn("Current date: 14 December 2026", instr_1)
        self.assertIn("Current time: 09:05 AM", instr_1)
        self.assertIn("Current date: 15 December 2026", instr_2)
        self.assertIn("Current time: 09:30 PM", instr_2)

    def test_04_mocked_datetime_produces_predictable_relative_dates(self) -> None:
        new_years_eve = datetime(
            2026, 12, 31, 23, 45, tzinfo=ZoneInfo("Asia/Kolkata")
        )
        with patch("utils.helpers.datetime") as mock_dt:
            mock_dt.now.return_value = new_years_eve
            today_ans = try_answer_date_query("What is today's date?")
            tomorrow_ans = try_answer_date_query("What is tomorrow's date?")
            yesterday_ans = try_answer_date_query("What was yesterday's date?")
            day_ans = try_answer_date_query("What day is today?")
            time_ans = try_answer_date_query("What is the current time in India?")
            year_ans = try_answer_date_query("What is the current year?")

        self.assertEqual(
            today_ans,
            "Today's date is 31 December 2026 (Thursday), according to India Standard Time.",
        )
        self.assertEqual(
            tomorrow_ans,
            "Tomorrow's date is 01 January 2027 (Friday), according to India Standard Time.",
        )
        self.assertEqual(
            yesterday_ans,
            "Yesterday's date was 30 December 2026 (Wednesday), according to India Standard Time.",
        )
        self.assertIn("Thursday, 31 December 2026", day_ans or "")
        self.assertIn("11:45 PM", time_ans or "")
        self.assertIn("2026", year_ans or "")

    def test_05_date_context_included_in_gemini_request_instructions(self) -> None:
        fake_client = _FakeGenAIClient(replies=["In 7 days it will be 21 December 2026."])
        settings = _make_settings(gemini_api_key="test-key")
        service = AIService(settings, client=fake_client)

        fixed = datetime(2026, 12, 14, 16, 10, tzinfo=ZoneInfo("Asia/Kolkata"))
        with patch("utils.helpers.datetime") as mock_dt:
            mock_dt.now.return_value = fixed
            service.send_message("What date will it be after 7 days?")

        self.assertEqual(len(fake_client.models.calls), 1)
        sys_instr = fake_client.models.calls[0]["config"].system_instruction
        self.assertIn("Current date: 14 December 2026", sys_instr)
        self.assertIn("Never claim that you do not have access", sys_instr)
        self.assertIn("Use Asia/Kolkata as the application timezone.", sys_instr)
        self.assertIn(DEFAULT_SYSTEM_INSTRUCTION, sys_instr)

    def test_06_todays_date_query_returns_valid_current_date(self) -> None:
        settings = _make_settings(gemini_api_key="test-key")
        service = AIService(settings, client=_FakeGenAIClient())
        expected_date = get_current_datetime().strftime("%d %B %Y")

        for query in ("TODAYS DATE", "TODAY'S DATE", "What is today's date?"):
            resp = service.send_message(query)
            self.assertIn(expected_date, resp.text)
            self.assertIn("India Standard Time", resp.text)

    def test_07_ordinary_technical_questions_still_reach_gemini(self) -> None:
        fake_client = _FakeGenAIClient(replies=["Python is a high-level language."])
        settings = _make_settings(gemini_api_key="test-key")
        service = AIService(settings, client=fake_client)

        for tech_q in (
            "Explain Python in simple words.",
            "Explain how datetime works in Python.",
            "Create a seven-day study plan.",
            "How many days until 1 January?",
        ):
            fake_client.models._replies.append("Tech or relative reply.")
            resp = service.send_message(tech_q)
            self.assertTrue(resp.text)

        self.assertEqual(len(fake_client.models.calls), 4)

    def test_08_missing_api_key_handling_remains_unchanged(self) -> None:
        settings = _make_settings(gemini_api_key="")
        service = AIService(settings)
        for prompt in ("Hello NEXORA", "TODAY'S DATE"):
            with self.assertRaises(AIConfigurationError):
                service.send_message(prompt)

    def test_09_simple_date_queries_avoid_unnecessary_gemini_api_call(self) -> None:
        fake_client = _FakeGenAIClient(replies=["Should not be used"])
        settings = _make_settings(gemini_api_key="test-key")
        service = AIService(settings, client=fake_client)

        resp = service.send_message("TODAY'S DATE")
        self.assertIn("Today's date is", resp.text)
        self.assertEqual(len(fake_client.models.calls), 0)

    def test_10_leap_year_utc_to_ist_boundary_and_invalid_inputs(self) -> None:
        # Leap year 2024: Feb 28 -> Feb 29, Mar 1 -> Feb 29.
        feb_28_leap = datetime(2024, 2, 28, 12, 0, tzinfo=ZoneInfo("Asia/Kolkata"))
        mar_01_leap = datetime(2024, 3, 1, 12, 0, tzinfo=ZoneInfo("Asia/Kolkata"))
        self.assertIn(
            "29 February 2024 (Thursday)",
            try_answer_date_query("What is tomorrow's date?", now=feb_28_leap) or "",
        )
        self.assertIn(
            "29 February 2024 (Thursday)",
            try_answer_date_query("What was yesterday's date?", now=mar_01_leap) or "",
        )

        # Non-leap year 2026: Feb 28 -> Mar 1, Mar 1 -> Feb 28.
        feb_28_non_leap = datetime(2026, 2, 28, 12, 0, tzinfo=ZoneInfo("Asia/Kolkata"))
        mar_01_non_leap = datetime(2026, 3, 1, 12, 0, tzinfo=ZoneInfo("Asia/Kolkata"))
        self.assertIn(
            "01 March 2026 (Sunday)",
            try_answer_date_query("What is tomorrow's date?", now=feb_28_non_leap) or "",
        )
        self.assertIn(
            "28 February 2026 (Saturday)",
            try_answer_date_query("What was yesterday's date?", now=mar_01_non_leap) or "",
        )

        # Dec 31 20:00 UTC is already Jan 1 01:30 AM IST in Asia/Kolkata.
        utc_ny_eve = datetime(2026, 12, 31, 20, 0, tzinfo=timezone.utc)
        ist_context = get_current_date_context(now=utc_ny_eve)
        self.assertIn("Current date: 01 January 2027", ist_context)
        self.assertIn("Current day: Friday", ist_context)
        self.assertIn("Current time: 01:30 AM", ist_context)
        self.assertIn(
            "01 January 2027",
            try_answer_date_query("What time is it in India?", now=utc_ny_eve) or "",
        )

        # Empty or invalid input returns None safely without crashing.
        self.assertIsNone(try_answer_date_query(""))
        self.assertIsNone(try_answer_date_query("   "))
        self.assertIsNone(try_answer_date_query(None))  # type: ignore[arg-type]

    def test_network_exceptions_convert_to_ai_provider_error_without_secret_leak(
        self,
    ) -> None:
        secret = "network-secret-key-xyz"
        settings = _make_settings(gemini_api_key=secret)

        for exc in (
            ConnectionError(f"DNS lookup failed using {secret}"),
            TimeoutError(f"Read timed out with payload {secret}"),
        ):
            svc = AIService(settings, client=_FakeGenAIClient(error=exc))
            with self.assertRaises(AIProviderError) as ctx:
                svc.send_message("Hello")
            msg = str(ctx.exception)
            self.assertIn("internet connection", msg.lower())
            self.assertNotIn(secret, msg)
            self.assertNotIn("DNS lookup failed", msg)
            self.assertNotIn("Read timed out", msg)

    def test_history_truncation_respects_max_history_messages(self) -> None:
        fake_client = _FakeGenAIClient(replies=["Truncated-context answer."])
        settings = _make_settings(gemini_api_key="test-key")
        service = AIService(settings, client=fake_client)

        # Create 24 prior messages (12 turns > MAX_HISTORY_MESSAGES = 20).
        history: list[ChatMessage] = []
        for idx in range(12):
            history.append(ChatMessage(role="user", content=f"User turn {idx}"))
            history.append(
                ChatMessage(role="assistant", content=f"Assistant turn {idx}")
            )
        self.assertGreater(len(history), MAX_HISTORY_MESSAGES)

        result = service.send_message("Latest question", history=history)
        self.assertEqual(result.text, "Truncated-context answer.")

        last_call = fake_client.models.calls[-1]
        contents = last_call["contents"]
        self.assertEqual(len(contents), MAX_HISTORY_MESSAGES + 1)

        sent_texts = [c.parts[0].text for c in contents]
        self.assertNotIn("User turn 0", sent_texts)
        self.assertNotIn("Assistant turn 1", sent_texts)
        self.assertEqual(sent_texts[0], "User turn 2")
        self.assertEqual(sent_texts[-2], "Assistant turn 11")
        self.assertEqual(sent_texts[-1], "Latest question")
        self.assertEqual(contents[-1].role, "user")
        self.assertEqual(
            [c.role for c in contents],
            ["user", "model"] * (MAX_HISTORY_MESSAGES // 2) + ["user"],
        )
        self.assertIn(
            DEFAULT_SYSTEM_INSTRUCTION,
            last_call["config"].system_instruction,
        )
        self.assertIn(
            "Timezone: Asia/Kolkata",
            last_call["config"].system_instruction,
        )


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

            with (
                patch.dict(os.environ, clean_env, clear=True),
                patch("config.settings.load_dotenv"),
            ):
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
                    fake_client.models._errors = [
                        genai_errors.ClientError(
                            429,
                            {"error": {"message": "Quota exceeded"}},
                        )
                    ]
                    app.chat_input[0].set_value("Will fail with quota error").run(
                        timeout=10
                    )
                    self.assertFalse(app.exception)
                    self.assertEqual(app.session_state[CHAT_HISTORY_KEY], [])
                    self.assertIn(CHAT_ERROR_KEY, app.session_state)
                    self.assertEqual(len(app.error), 1)

                reset_settings_cache()

    def test_first_message_enables_new_conversation_immediately(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "first_msg.db"
            fake_client = _FakeGenAIClient(replies=["First turn reply."])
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

                    new_btn = next(
                        b for b in app.button if b.key == "ai_chat_new_conversation"
                    )
                    self.assertTrue(new_btn.disabled)

                    app.chat_input[0].set_value("What is SQLite?").run(timeout=10)
                    self.assertFalse(app.exception)
                    self.assertEqual(len(fake_client.models.calls), 1)

                    new_btn_after = next(
                        b for b in app.button if b.key == "ai_chat_new_conversation"
                    )
                    self.assertFalse(new_btn_after.disabled)
                    self.assertTrue(
                        any("First turn reply." in m.value for m in app.markdown)
                    )
                reset_settings_cache()

    def test_first_turn_error_enables_new_conversation_and_resets_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "first_err.db"
            fake_client = _FakeGenAIClient(
                error=genai_errors.ClientError(
                    429,
                    {"error": {"message": "Quota exceeded"}},
                ),
                replies=["Fresh conversation reply."],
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

                    app.chat_input[0].set_value("First failing prompt").run(timeout=10)
                    self.assertFalse(app.exception)
                    self.assertEqual(len(app.error), 1)
                    self.assertEqual(app.session_state[CHAT_HISTORY_KEY], [])

                    new_btn = next(
                        b for b in app.button if b.key == "ai_chat_new_conversation"
                    )
                    self.assertFalse(new_btn.disabled)

                    new_btn.click().run(timeout=10)
                    self.assertFalse(app.exception)
                    self.assertEqual(app.session_state[CHAT_HISTORY_KEY], [])
                    self.assertNotIn(CHAT_ERROR_KEY, app.session_state)
                    self.assertEqual(len(app.error), 0)
                    self.assertFalse(app.chat_input[0].disabled)

                    app.chat_input[0].set_value("Fresh start").run(timeout=10)
                    self.assertFalse(app.exception)
                    self.assertEqual(len(app.session_state[CHAT_HISTORY_KEY]), 2)
                    self.assertEqual(
                        app.session_state[CHAT_HISTORY_KEY][1]["content"],
                        "Fresh conversation reply.",
                    )
                reset_settings_cache()

    def test_whitespace_only_prompt_warns_without_api_call(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "whitespace.db"
            fake_client = _FakeGenAIClient(replies=["Should not be called"])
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

                    app.chat_input[0].set_value("   \n\t  ").run(timeout=10)
                    self.assertFalse(app.exception)
                    self.assertEqual(len(fake_client.models.calls), 0)
                    self.assertEqual(app.session_state[CHAT_HISTORY_KEY], [])
                    self.assertTrue(
                        any("non-empty" in w.value.lower() for w in app.warning)
                    )
                reset_settings_cache()

    def test_consecutive_api_failures_and_network_error_show_single_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "consecutive_err.db"
            fake_client = _FakeGenAIClient(
                errors=[
                    genai_errors.ClientError(
                        429,
                        {"error": {"message": "Quota exceeded"}},
                    ),
                    TimeoutError("Socket timed out"),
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

                    app.chat_input[0].set_value("Attempt 1").run(timeout=10)
                    self.assertFalse(app.exception)
                    self.assertEqual(len(app.error), 1)
                    self.assertIn("429", app.error[0].value)

                    app.chat_input[0].set_value("Attempt 2").run(timeout=10)
                    self.assertFalse(app.exception)
                    self.assertEqual(len(app.error), 1)
                    self.assertIn("internet connection", app.error[0].value.lower())
                    self.assertNotIn("429", app.error[0].value)

                    new_btn = next(
                        b for b in app.button if b.key == "ai_chat_new_conversation"
                    )
                    new_btn.click().run(timeout=10)
                    self.assertFalse(app.exception)
                    self.assertEqual(len(app.error), 0)
                    self.assertNotIn(CHAT_ERROR_KEY, app.session_state)
                reset_settings_cache()

    def test_honest_status_caption_before_and_after_live_response(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "honest_status.db"
            fake_client = _FakeGenAIClient(replies=["Verified live response."])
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
                    self.assertTrue(
                        any("awaiting live request" in c.value for c in app.caption)
                    )
                    self.assertNotIn(CHAT_VERIFIED_MODEL_KEY, app.session_state)

                    # Deterministic local date reply must NOT mark live Gemini verified.
                    app.chat_input[0].set_value("What is today's date?").run(timeout=10)
                    self.assertFalse(app.exception)
                    self.assertNotIn(CHAT_VERIFIED_MODEL_KEY, app.session_state)

                    # Real API call marks verified model in session state.
                    app.chat_input[0].set_value("What is Python?").run(timeout=10)
                    self.assertFalse(app.exception)
                    self.assertEqual(
                        app.session_state[CHAT_VERIFIED_MODEL_KEY],
                        "gemini-2.5-flash",
                    )
                    self.assertTrue(any("Verified" in c.value for c in app.caption))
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
