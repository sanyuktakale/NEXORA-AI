"""Gemini LLM service placeholder for future NEXORA AI cycles."""

from __future__ import annotations

from config.settings import Settings


class AIService:
    """Placeholder for future Gemini LLM question-answering integration."""

    def __init__(self, settings: Settings) -> None:
        self._has_api_key = settings.has_gemini_key

    @property
    def is_configured(self) -> bool:
        """Return True when `GEMINI_API_KEY` is present in environment settings."""
        return self._has_api_key

    def generate_response(self, prompt: str) -> str:
        """Generate an AI response (planned for a future cycle)."""
        raise NotImplementedError(
            "Gemini AI integration is planned for an upcoming cycle."
        )
