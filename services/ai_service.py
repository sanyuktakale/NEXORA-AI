"""Pure-Python Gemini AI chat service using the official `google-genai` SDK.

This module intentionally avoids importing `streamlit` so AI API calls,
system instructions, history formatting, and error handling remain isolated
and straightforward to unit-test.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from config.settings import DEFAULT_GEMINI_MODEL, Settings
from utils.helpers import get_logger

LOGGER = get_logger("nexora.services.ai")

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
        """Return the active system instruction sent to Gemini."""
        return self._system_instruction

    def _get_client(self) -> Any:
        """Lazily create and reuse a `google.genai.Client` when configured."""
        if not self.is_configured:
            raise AIConfigurationError(
                "Gemini API key is missing. Copy `.env.example` to `.env` and "
                "set `GEMINI_API_KEY` to enable AI Chat."
            )
        if self._client is None:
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

        client = self._get_client()
        clean_message = message.strip()
        contents = self._build_contents(clean_message, history=history)
        config = genai_types.GenerateContentConfig(
            system_instruction=self._system_instruction,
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
                    if "gemini" in m.lower() and m != active_model
                ]
                if fallback_models:
                    active_model = fallback_models[0]
                    try:
                        response = self._call_generate_content(
                            client, active_model, contents, config
                        )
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

        reply_text = (getattr(response, "text", None) or "").strip()
        if not reply_text:
            raise AIProviderError(
                "Gemini returned an empty response. Please try rephrasing your question."
            )
        return ChatResponse(text=reply_text, model=active_model)

    def generate_response(self, prompt: str) -> str:
        """Convenience wrapper returning plain text for single-turn prompts."""
        return self.send_message(prompt).text
