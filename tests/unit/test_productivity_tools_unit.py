"""Modular pytest unit tests for Cycle 12 AI Productivity Tools service."""

from __future__ import annotations

import pytest

from config.settings import Settings
from services.ai_service import AIConfigurationError, AIService
from services.ai_tools_service import (
    AI_TOOL_KEYS,
    MAX_SHORT_OPTION_CHARS,
    MAX_TOOL_INPUT_CHARS,
    AIToolsService,
    AIToolValidationError,
)

pytestmark = pytest.mark.unit


def test_all_six_tools_construct_prompts_and_handle_braces(
    isolated_settings: Settings,
    fake_gemini_client_factory,
) -> None:
    client = fake_gemini_client_factory(replies=[f"Output for {k}" for k in AI_TOOL_KEYS])
    ai_svc = AIService(isolated_settings, client=client)
    tools = AIToolsService(ai_svc)

    assert len(tools.list_tools()) == 6
    brace_payload = "Sample dict {'k': 'v'} with {placeholder} tokens."

    for key in AI_TOOL_KEYS:
        res = tools.run_tool(key, brace_payload)
        assert res.tool_key == key
        assert f"Output for {key}" in res.output_text
        assert res.input_char_count == len(brace_payload)
        assert "not externally verified" in res.disclaimer.lower()

    assert len(client.models.calls) == 6


def test_productivity_tools_validation_errors(
    isolated_settings: Settings,
    fake_gemini_client_factory,
) -> None:
    tools = AIToolsService(AIService(isolated_settings, client=fake_gemini_client_factory()))

    with pytest.raises(AIToolValidationError):
        tools.run_tool("nonexistent_tool", "Valid input")
    with pytest.raises(AIToolValidationError):
        tools.run_tool("text_summarizer", "   \n  ")
    with pytest.raises(AIToolValidationError):
        tools.run_tool("text_summarizer", "x" * (MAX_TOOL_INPUT_CHARS + 1))
    with pytest.raises(AIToolValidationError):
        tools.build_prompt(
            "text_summarizer", "Valid", options={"summary_format": "Unsupported Format"}
        )
    with pytest.raises(AIToolValidationError):
        tools.build_prompt(
            "email_generator",
            "Valid",
            options={"recipient": "r" * (MAX_SHORT_OPTION_CHARS + 1)},
        )
    with pytest.raises(AIToolValidationError):
        tools.build_prompt("grammar_improver", "Valid", options={"include_notes": "true"})

    no_key = type(isolated_settings)(**{**isolated_settings.__dict__, "gemini_api_key": ""})
    unconfigured = AIToolsService(AIService(no_key))
    with pytest.raises(AIConfigurationError):
        unconfigured.run_tool("text_summarizer", "Summarize this.")
