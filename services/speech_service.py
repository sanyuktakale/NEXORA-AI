"""Gnani speech/voice service placeholder for future NEXORA AI cycles."""

from __future__ import annotations

from pathlib import Path

from config.settings import Settings


class SpeechService:
    """Placeholder for future Gnani speech-to-text / voice features."""

    def __init__(self, settings: Settings) -> None:
        self._has_api_key = settings.has_gnani_key

    @property
    def is_configured(self) -> bool:
        """Return True when `GNANI_API_KEY` is present in environment settings."""
        return self._has_api_key

    def transcribe_audio(self, audio_path: Path) -> str:
        """Transcribe an audio recording (planned for a future cycle)."""
        raise NotImplementedError(
            "Gnani speech integration is planned for an upcoming cycle."
        )
