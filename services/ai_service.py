"""Pure-Python Gemini AI chat service using the official `google-genai` SDK.

This module intentionally avoids importing `streamlit` so AI API calls,
system instructions, history formatting, and error handling remain isolated
and straightforward to unit-test.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
import re
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from config.settings import DEFAULT_GEMINI_MODEL, Settings
from utils.helpers import (
    APP_TIMEZONE_NAME,
    get_current_date_context,
    get_current_datetime,
    get_logger,
    resolve_app_datetime,
)

LOGGER = get_logger("nexora.services.ai")

DEFAULT_MAX_OUTPUT_TOKENS = 2048
DEFAULT_TEMPERATURE = 0.4
MAX_HISTORY_MESSAGES = 20
MAX_INPUT_CHARS = 4000
DEFAULT_REQUEST_TIMEOUT_MS = 30_000
DEFAULT_RETRY_ATTEMPTS = 2

DEFAULT_SYSTEM_INSTRUCTION = (
    "You are NEXORA AI, a helpful and professional personal knowledge assistant. "
    "Explain technical topics clearly and objectively in beginner-friendly language, "
    "using short paragraphs, bullet points, or runnable code blocks when helpful. "
    "Avoid exaggerated claims or hype, state technical distinctions accurately "
    "(for example, compiling source code to bytecode versus executing it on an "
    "interpreter/virtual machine), and when writing code include an explanation, "
    "sample input/output, and edge-case handling. Admit honestly when you do not "
    "know something or cannot verify a fact, and never invent answers for unknown "
    "technologies or events. In this release, you do not have access to the user's "
DEFAULT_MAX_OUTPUT_TOKENS = 1024
DEFAULT_TEMPERATURE = 0.4
MAX_HISTORY_MESSAGES = 20

DEFAULT_SYSTEM_INSTRUCTION = (
    "You are NEXORA AI, a helpful and professional personal knowledge assistant. "
    "Explain technical topics simply, structure your answers clearly with short "
    "paragraphs or bullet points when helpful, and admit honestly when you do not "
    "know something. In this release, you do not have access to the user's "
    "uploaded documents or personal notes, and RAG/vector search is not active "
    "yet—never pretend to read uploaded files or claim document retrieval exists."
)

DATE_TIME_INSTRUCTION_TEMPLATE = (
    "You have access to the current date and time supplied by the application.\n\n"
    "{date_context}\n\n"
    "Use this information whenever the user asks:\n"
    "- Today's date.\n"
    "- Current date.\n"
    "- Current time.\n"
    "- What day is today.\n"
    "- Tomorrow's date.\n"
    "- Yesterday's date.\n"
    "- Upcoming dates relative to today.\n\n"
    "Never claim that you do not have access to the current date or time when "
    "this context is supplied.\n"
    "Calculate relative dates accurately.\n"
    f"Use {APP_TIMEZONE_NAME} as the application timezone.\n"
    "Do not invent a date or time."
)

_TODAY_DATE_QUERIES: frozenset[str] = frozenset(
    {
        "todays date",
        "today's date",
        "today date",
        "current date",
        "date today",
        "what is todays date",
        "what is today's date",
        "whats todays date",
        "whats today's date",
        "what's todays date",
        "what's today's date",
        "what is the current date",
        "what is the date today",
        "tell me todays date",
        "tell me today's date",
    }
)
_TODAY_DAY_QUERIES: frozenset[str] = frozenset(
    {
        "what day is today",
        "what day is it",
        "what day is it today",
        "today day",
        "todays day",
        "today's day",
        "current day",
        "which day is today",
    }
)
_CURRENT_TIME_QUERIES: frozenset[str] = frozenset(
    {
        "current time",
        "what is the current time",
        "what's the current time",
        "what time is it",
        "what time is it in india",
        "what is the time",
        "what's the time",
        "what is the current time in india",
        "what is current time in india",
        "current time in india",
        "time in india",
        "time now",
    }
)
_TOMORROW_DATE_QUERIES: frozenset[str] = frozenset(
    {
        "tomorrows date",
        "tomorrow's date",
        "tomorrow date",
        "date tomorrow",
        "what is tomorrows date",
        "what is tomorrow's date",
        "what's tomorrows date",
        "what's tomorrow's date",
        "what will be tomorrows date",
        "what will be tomorrow's date",
    }
)
_YESTERDAY_DATE_QUERIES: frozenset[str] = frozenset(
    {
        "yesterdays date",
        "yesterday's date",
        "yesterday date",
        "date yesterday",
        "what was yesterdays date",
        "what was yesterday's date",
        "what is yesterdays date",
        "what is yesterday's date",
    }
)
_CURRENT_YEAR_QUERIES: frozenset[str] = frozenset(
    {
        "what is the current year",
        "what year is it",
        "current year",
    }
)


def _normalize_date_query(message: str) -> str:
    """Normalize punctuation and spacing for exact simple date-query matching."""
    cleaned = message.strip().replace("\u2019", "'").lower()
    cleaned = re.sub(r"[?!.,:;]+$", "", cleaned).strip()
    return re.sub(r"\s+", " ", cleaned)


def try_answer_date_query(
    message: str,
    now: datetime | None = None,
) -> str | None:
    """Return a deterministic India Standard Time answer for simple date/time queries.

    Returns `None` for complex date questions or ordinary chat so those continue
    to Gemini with the dynamically injected date/time system context.
    """
    if not isinstance(message, str):
        return None
    normalized = _normalize_date_query(message)
    if not normalized:
        return None

    if normalized in _TODAY_DATE_QUERIES:
        current = resolve_app_datetime(now=now, timezone_name=APP_TIMEZONE_NAME)
        return (
            f"Today's date is {current.strftime('%d %B %Y')} "
            f"({current.strftime('%A')}), according to India Standard Time."
        )
    if normalized in _TODAY_DAY_QUERIES:
        current = resolve_app_datetime(now=now, timezone_name=APP_TIMEZONE_NAME)
        return (
            f"Today is {current.strftime('%A')}, {current.strftime('%d %B %Y')} "
            "according to India Standard Time."
        )
    if normalized in _CURRENT_TIME_QUERIES:
        current = resolve_app_datetime(now=now, timezone_name=APP_TIMEZONE_NAME)
        return (
            f"The current time in India is {current.strftime('%I:%M %p')} "
            f"on {current.strftime('%d %B %Y')} (India Standard Time)."
        )
    if normalized in _TOMORROW_DATE_QUERIES:
        current = resolve_app_datetime(now=now, timezone_name=APP_TIMEZONE_NAME)
        tomorrow = current + timedelta(days=1)
        return (
            f"Tomorrow's date is {tomorrow.strftime('%d %B %Y')} "
            f"({tomorrow.strftime('%A')}), according to India Standard Time."
        )
    if normalized in _YESTERDAY_DATE_QUERIES:
        current = resolve_app_datetime(now=now, timezone_name=APP_TIMEZONE_NAME)
        yesterday = current - timedelta(days=1)
        return (
            f"Yesterday's date was {yesterday.strftime('%d %B %Y')} "
            f"({yesterday.strftime('%A')}), according to India Standard Time."
        )
    if normalized in _CURRENT_YEAR_QUERIES:
        current = resolve_app_datetime(now=now, timezone_name=APP_TIMEZONE_NAME)
        return (
            f"The current year is {current.strftime('%Y')}, "
            "according to India Standard Time."
        )
    return None


def build_system_instruction(
    base_instruction: str = DEFAULT_SYSTEM_INSTRUCTION,
    now: datetime | None = None,
) -> str:
    """Combine base system instructions with fresh real-time date/time context."""
    date_context = get_current_date_context(now=now, timezone_name=APP_TIMEZONE_NAME)
    date_block = DATE_TIME_INSTRUCTION_TEMPLATE.format(date_context=date_context)
    return f"{base_instruction.strip()}\n\n{date_block}"


class AIServiceError(Exception):
    """Base exception for Gemini AI service errors."""


class AIConfigurationError(AIServiceError):
    """Raised when `GEMINI_API_KEY` or required AI configuration is missing."""


class AIValidationError(AIServiceError):
    """Raised when user input to the chat service is empty or invalid."""


class AIProviderError(AIServiceError):
    """Raised when the Gemini API returns an error, quota limit, or empty output."""


@dataclass(frozen=True)
class ChatMessage:
    """Represents a single turn in an in-session chat conversation."""

    role: str
    content: str


@dataclass(frozen=True)
class ChatResponse:
    """Structured response returned by `AIService.send_message()`."""

    text: str
    model: str
    truncated: bool = False
    total_tokens: int | None = None
    from_api: bool = True


_EXCLUDED_MODEL_TAGS: tuple[str, ...] = (
    "tts",
    "image",
    "nano-banana",
    "transcribe",
    "lyria",
    "robotics",
    "computer-use",
    "deep-research",
    "customtools",
    "embedding",
)


def _is_text_chat_model(model_name: str) -> bool:
    """Return True if `model_name` looks like a standard Gemini text-chat model."""
    lower = model_name.lower()
    if "gemini" not in lower:
        return False
    return not any(tag in lower for tag in _EXCLUDED_MODEL_TAGS)


def _normalize_message(item: ChatMessage | dict[str, str]) -> ChatMessage:
    """Normalize dict or `ChatMessage` history entries."""
    if isinstance(item, ChatMessage):
        return item
    return ChatMessage(
        role=str(item.get("role", "")).strip(),
        content=str(item.get("content", "")),
    )


class AIService:
    """Manages Gemini chat requests via the official `google-genai` SDK."""

    def __init__(
        self,
        settings: Settings,
        client: Any | None = None,
        system_instruction: str | None = None,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
        request_timeout_ms: int = DEFAULT_REQUEST_TIMEOUT_MS,
        max_input_chars: int = MAX_INPUT_CHARS,
    ) -> None:
        self._api_key = settings.gemini_api_key.strip()
        self._model_name = settings.gemini_model.strip() or DEFAULT_GEMINI_MODEL
        self._client = client
        self._system_instruction = (
            system_instruction.strip()
            if system_instruction and system_instruction.strip()
            else DEFAULT_SYSTEM_INSTRUCTION
        )
        self._max_output_tokens = max_output_tokens
        self._temperature = temperature
        self._request_timeout_ms = request_timeout_ms
        self._max_input_chars = max_input_chars

    @property
    def is_configured(self) -> bool:
        """Return True when a non-empty `GEMINI_API_KEY` is configured."""
        return bool(self._api_key)

    @property
    def model_name(self) -> str:
        """Return the configured Gemini model identifier."""
        return self._model_name

    @property
    def system_instruction(self) -> str:
        """Return the base system instruction template."""
        return self._system_instruction

    def build_request_system_instruction(self, now: datetime | None = None) -> str:
        """Build fresh system instructions containing the current Asia/Kolkata time."""
        return build_system_instruction(self._system_instruction, now=now)

    def _get_client(self) -> Any:
        """Lazily create and reuse a `google.genai.Client` when configured."""
        if not self.is_configured:
            raise AIConfigurationError(
                "Gemini API key is missing. Copy `.env.example` to `.env` and "
                "set `GEMINI_API_KEY` to enable AI Chat."
            )
        if self._client is None:
            http_options = genai_types.HttpOptions(
                timeout=self._request_timeout_ms,
                retry_options=genai_types.HttpRetryOptions(
                    attempts=DEFAULT_RETRY_ATTEMPTS,
                    initial_delay=1.0,
                    max_delay=4.0,
                ),
            )
            self._client = genai.Client(
                api_key=self._api_key,
                http_options=http_options,
            )
            self._client = genai.Client(api_key=self._api_key)
        return self._client

    def list_available_models(self) -> list[str]:
        """Return `generateContent`-capable model IDs available to the account."""
        client = self._get_client()
        available: list[str] = []
        try:
            for model in client.models.list():
                actions = getattr(model, "supported_actions", None) or []
                name = str(getattr(model, "name", "")).removeprefix("models/")
                if name and "generateContent" in actions:
                    available.append(name)
        except Exception as exc:
            LOGGER.warning("Unable to list Gemini models: %s", type(exc).__name__)
            return []
        return available

    def _build_contents(
        self,
        user_message: str,
        history: Sequence[ChatMessage | dict[str, str]] | None = None,
    ) -> list[genai_types.Content]:
        """Build structured multi-turn `Content` items for `generate_content`."""
        contents: list[genai_types.Content] = []
        if history:
            recent = list(history)[-MAX_HISTORY_MESSAGES:]
            for raw_item in recent:
                item = _normalize_message(raw_item)
                clean_text = item.content.strip()
                if not clean_text:
                    continue
                # Gemini expects `"user"` and `"model"` roles in content history.
                gemini_role = "model" if item.role in {"assistant", "model"} else "user"
                contents.append(
                    genai_types.Content(
                        role=gemini_role,
                        parts=[genai_types.Part.from_text(text=clean_text)],
                    )
                )

        contents.append(
            genai_types.Content(
                role="user",
                parts=[genai_types.Part.from_text(text=user_message)],
            )
        )
        return contents

    def _map_api_error(self, exc: genai_errors.APIError) -> AIProviderError:
        """Convert SDK `APIError` exceptions into safe, actionable user messages."""
        code = getattr(exc, "code", None)
        LOGGER.warning("Gemini API error occurred (status=%s)", code)

        if code in {401, 403}:
            return AIProviderError(
                "Gemini API authentication failed. Verify that `GEMINI_API_KEY` "
                "in `.env` is valid and has Gemini API access enabled."
            )
        if code == 429:
            return AIProviderError(
                "Gemini API quota or rate limit exceeded (HTTP 429). Wait a "
                "moment and try again, or check your Google AI Studio quota."
            )
        if code == 404:
            return AIProviderError(
                f"Configured Gemini model '{self._model_name}' was not found or "
                "is unavailable for this account. Set `GEMINI_MODEL` in `.env` "
                "to an available model."
            )
        if code == 400:
            return AIProviderError(
                "Gemini could not process the request (HTTP 400). Try shortening "
                "or rephrasing your message."
            )
        if code is not None and 500 <= int(code) < 600:
            return AIProviderError(
                f"Gemini service is temporarily unavailable (HTTP {code}). "
                "Please try again in a moment."
            )
        return AIProviderError(
            f"Gemini API returned an unexpected error (HTTP {code or 'unknown'}). "
            "Please try again shortly."
        )

    def _call_generate_content(
        self,
        client: Any,
        model_name: str,
        contents: list[genai_types.Content],
        config: genai_types.GenerateContentConfig,
    ) -> Any:
        """Invoke `client.models.generate_content` with current SDK parameters."""
        return client.models.generate_content(
            model=model_name,
            contents=contents,
            config=config,
        )

    def send_message(
        self,
        message: str,
        history: Sequence[ChatMessage | dict[str, str]] | None = None,
    ) -> ChatResponse:
        """Send a user message with optional session history and return Gemini's reply."""
        if not isinstance(message, str) or not message.strip():
            raise AIValidationError("Please enter a message before sending.")

        clean_message = message.strip()
        if len(clean_message) > self._max_input_chars:
            raise AIValidationError(
                f"Message is too long ({len(clean_message)} characters). "
                f"Please keep prompts under {self._max_input_chars} characters."
            )

        client = self._get_client()

        deterministic_reply = try_answer_date_query(clean_message)
        if deterministic_reply is not None:
            return ChatResponse(
                text=deterministic_reply,
                model=self._model_name,
                from_api=False,
            )
        client = self._get_client()
        clean_message = message.strip()

        deterministic_reply = try_answer_date_query(clean_message)
        if deterministic_reply is not None:
            return ChatResponse(text=deterministic_reply, model=self._model_name)

        contents = self._build_contents(clean_message, history=history)
        config = genai_types.GenerateContentConfig(
            system_instruction=self.build_request_system_instruction(),
            max_output_tokens=self._max_output_tokens,
            temperature=self._temperature,
        )

        active_model = self._model_name
        try:
            response = self._call_generate_content(
                client, active_model, contents, config
            )
        except genai_errors.APIError as exc:
            # If the default model is unavailable (404), check account models once.
            if getattr(exc, "code", None) == 404:
                fallback_models = [
                    m
                    for m in self.list_available_models()
                    if _is_text_chat_model(m) and m != active_model
                ]
                if fallback_models:
                    active_model = fallback_models[0]
                    try:
                        response = self._call_generate_content(
                            client, active_model, contents, config
                        )
                        # Cache resolved fallback model so subsequent turns avoid repeated 404s.
                        self._model_name = active_model
                    except genai_errors.APIError as retry_exc:
                        raise self._map_api_error(retry_exc) from retry_exc
                    except Exception as retry_exc:
                        LOGGER.warning(
                            "Gemini request failed during fallback (%s)",
                            type(retry_exc).__name__,
                        )
                        raise AIProviderError(
                            "Unable to connect to the Gemini API. Please check "
                            "your internet connection and try again."
                        ) from retry_exc
                else:
                    raise self._map_api_error(exc) from exc
            else:
                raise self._map_api_error(exc) from exc
        except Exception as exc:
            LOGGER.warning("Gemini request failed (%s)", type(exc).__name__)
            raise AIProviderError(
                "Unable to connect to the Gemini API. Please check your "
                "internet connection and try again."
            ) from exc

        candidates = getattr(response, "candidates", None) or []
        finish_reason = (
            str(getattr(candidates[0], "finish_reason", "")).upper()
            if candidates
            else ""
        )
        truncated = "MAX_TOKENS" in finish_reason

        usage = getattr(response, "usage_metadata", None)
        total_tokens = (
            getattr(usage, "total_token_count", None) if usage is not None else None
        )

        reply_text = (getattr(response, "text", None) or "").strip()
        if not reply_text:
            prompt_feedback = getattr(response, "prompt_feedback", None)
            block_reason = getattr(prompt_feedback, "block_reason", None)
            if block_reason:
                raise AIProviderError(
                    "Gemini could not generate a response for that prompt due to "
                    "safety/content filters. Please rephrase your question."
                )
            raise AIProviderError(
                "Gemini returned an empty response. Please try rephrasing your question."
            )
        return ChatResponse(
            text=reply_text,
            model=active_model,
            truncated=truncated,
            total_tokens=total_tokens,
        )
        reply_text = (getattr(response, "text", None) or "").strip()
        if not reply_text:
            raise AIProviderError(
                "Gemini returned an empty response. Please try rephrasing your question."
            )
        return ChatResponse(text=reply_text, model=active_model)

    def generate_response(self, prompt: str) -> str:
        """Convenience wrapper returning plain text for single-turn prompts."""
        return self.send_message(prompt).text
