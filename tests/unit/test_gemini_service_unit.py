"""Modular pytest unit tests for Cycle 6 Gemini AIService using mocks."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

from google.genai import errors as genai_errors
import pytest

from config.settings import Settings
from services.ai_service import (
    MAX_HISTORY_MESSAGES,
    AIConfigurationError,
    AIProviderError,
    AIService,
    AIValidationError,
    ChatMessage,
    try_answer_date_query,
)

pytestmark = pytest.mark.unit


def test_missing_key_and_empty_inputs_fail_safely(isolated_settings: Settings) -> None:
    no_key = type(isolated_settings)(**{**isolated_settings.__dict__, "gemini_api_key": ""})
    svc = AIService(no_key)
    assert svc.is_configured is False
    with pytest.raises(AIConfigurationError):
        svc.send_message("Explain Python.")

    with pytest.raises(AIValidationError):
        svc.send_message("   ")
    with pytest.raises(AIValidationError):
        svc.generate_with_instruction("  ", system_instruction="Be concise")
    with pytest.raises(AIValidationError):
        svc.generate_with_instruction("Hello", system_instruction="  ")


def test_dynamic_date_injection_and_history_truncation_with_mocked_client(
    isolated_settings: Settings,
    fake_gemini_client_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixed = datetime(2026, 12, 15, 14, 30, tzinfo=ZoneInfo("Asia/Kolkata"))
    monkeypatch.setattr("utils.helpers.datetime", type("DT", (), {"now": staticmethod(lambda tz=None: fixed)}))

    assert "15 December 2026" in (try_answer_date_query("What is today's date?") or "")

    client = fake_gemini_client_factory(replies=["Mocked technical answer."])
    svc = AIService(isolated_settings, client=client)

    history = [
        ChatMessage(role="user" if i % 2 == 0 else "assistant", content=f"Turn {i}")
        for i in range(MAX_HISTORY_MESSAGES + 6)
    ]
    reply = svc.send_message("Explain dataclasses.", history=history)
    assert reply.text == "Mocked technical answer."
    assert len(client.models.calls) == 1

    sent = client.models.calls[0]
    assert len(sent["contents"]) == MAX_HISTORY_MESSAGES + 1
    assert sent["contents"][0].parts[0].text == "Turn 6"
    assert sent["contents"][-1].parts[0].text == "Explain dataclasses."
    sys_instr = sent["config"].system_instruction
    assert "Current date: 15 December 2026" in sys_instr
    assert "Asia/Kolkata" in sys_instr


def test_model_404_fallback_and_provider_error_mapping_never_leaks_secret(
    isolated_settings: Settings,
    fake_gemini_client_factory,
) -> None:
    secret = isolated_settings.gemini_api_key
    fallback_client = fake_gemini_client_factory(
        errors=[genai_errors.APIError(404, {"error": {"message": "Not found"}}, None)],
        replies=["Recovered via fallback model."],
        available_models=["gemini-2.5-flash-lite"],
    )
    svc = AIService(isolated_settings, client=fallback_client)
    res = svc.send_message("Explain unit testing.")
    assert res.text == "Recovered via fallback model."
    assert res.model == "gemini-2.5-flash-lite"

    for err, expected_fragment in (
        (genai_errors.APIError(429, {"error": {"message": f"quota {secret}"}}, None), "429"),
        (genai_errors.APIError(403, {"error": {"message": "denied"}}, None), "authentication"),
        (TimeoutError("network timeout"), "unable to connect"),
    ):
        err_client = fake_gemini_client_factory(errors=[err])
        err_svc = AIService(isolated_settings, client=err_client)
        with pytest.raises(AIProviderError) as exc_info:
            err_svc.send_message("Hello Gemini")
        msg = str(exc_info.value)
        assert expected_fragment in msg.lower()
        assert secret not in msg
