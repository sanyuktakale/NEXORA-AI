"""Pure-Python Gnani Prisma speech-to-text service for NEXORA AI (Cycle 11).

Uses the documented synchronous Gnani Vachana/Prisma REST STT endpoint
(`POST https://api.vachana.ai/stt/v3` with header `X-API-Key-ID`) and keeps all
HTTP, audio validation, and credential handling isolated from Streamlit UI code.
"""

from __future__ import annotations

from dataclasses import dataclass
import io
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
import wave

import requests

from config.settings import (
    DEFAULT_GNANI_LANGUAGE,
    DEFAULT_GNANI_MODEL,
    DEFAULT_GNANI_STT_URL,
    DEFAULT_GNANI_TIMEOUT_SECONDS,
    Settings,
)
from utils.helpers import get_logger

LOGGER = get_logger("nexora.services.speech")

MAX_AUDIO_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB REST /stt/v3 limit
MAX_AUDIO_DURATION_SECONDS = 30.0  # 30 seconds REST /stt/v3 limit

AUDIO_MIME_TYPES: dict[str, str] = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".aac": "audio/aac",
    ".m4a": "audio/mp4",
}
ALLOWED_AUDIO_EXTENSIONS: tuple[str, ...] = tuple(AUDIO_MIME_TYPES.keys())

SUPPORTED_GNANI_MODELS: tuple[str, ...] = (
    "prisma-v3.0",
    "prisma-v2.5",
)

SUPPORTED_GNANI_LANGUAGES: dict[str, str] = {
    "indic-auto": "Auto-detect (Indic + Indian English, prisma-v3.0)",
    "en-IN": "English (India)",
    "hi-IN": "Hindi (hi-IN)",
    "mr-IN": "Marathi (mr-IN)",
    "bn-IN": "Bengali (bn-IN)",
    "gu-IN": "Gujarati (gu-IN)",
    "pa-IN": "Punjabi (pa-IN)",
    "kn-IN": "Kannada (kn-IN)",
    "te-IN": "Telugu (te-IN)",
    "ta-IN": "Tamil (ta-IN)",
    "ml-IN": "Malayalam (ml-IN)",
}


class SpeechServiceError(Exception):
    """Base exception for Gnani speech-to-text failures."""


class SpeechConfigurationError(SpeechServiceError):
    """Raised when Gnani API credentials or endpoint configuration are missing/invalid."""


class SpeechValidationError(SpeechServiceError):
    """Raised when uploaded audio or request parameters fail validation."""


class SpeechProviderError(SpeechServiceError):
    """Raised when the Gnani API rejects a request, times out, or fails."""


@dataclass(frozen=True)
class TranscriptionResult:
    """Structured result returned by Gnani Prisma speech-to-text."""

    transcript: str
    model: str
    language_code: str
    detected_language_code: str | None = None
    request_id: str | None = None
    filename: str = ""
    file_size_bytes: int = 0
    duration_seconds: float | None = None
    processing_time_seconds: float | None = None


def _validate_endpoint_url(raw_url: str) -> str:
    """Verify the Gnani STT endpoint uses HTTPS (or localhost in explicit test configs)."""
    url = (raw_url or "").strip()
    if not url:
        raise SpeechConfigurationError(
            "Gnani STT endpoint URL is missing. Check `GNANI_STT_URL` configuration."
        )
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme == "https" and host:
        return url
    if parsed.scheme == "http" and host in {"localhost", "127.0.0.1"}:
        return url
    raise SpeechConfigurationError(
        "Gnani STT endpoint URL must use HTTPS (check `GNANI_STT_URL`)."
    )


def _sanitize_audio_filename(raw_name: str) -> str:
    """Normalize a user-supplied audio filename without exposing directory traversal."""
    normalized = (raw_name or "").replace("\\", "/").strip()
    basename = Path(normalized).name
    if not basename or basename in {".", ".."}:
        raise SpeechValidationError("Audio filename is missing or invalid.")
    return basename


def _inspect_wav_duration(audio_bytes: bytes) -> float:
    """Validate WAV container headers and return audio duration in seconds."""
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wav_file:
            framerate = wav_file.getframerate()
            nframes = wav_file.getnframes()
    except (wave.Error, EOFError) as exc:
        raise SpeechValidationError(
            "The uploaded WAV audio file appears invalid or corrupted."
        ) from exc

    if framerate <= 0 or nframes <= 0:
        raise SpeechValidationError("The uploaded WAV audio file contains no audio data.")

    duration = nframes / float(framerate)
    if duration > MAX_AUDIO_DURATION_SECONDS:
        raise SpeechValidationError(
            f"WAV audio duration ({duration:.1f}s) exceeds the {int(MAX_AUDIO_DURATION_SECONDS)}s "
            "limit for synchronous Gnani Prisma `/stt/v3` transcription."
        )
    return duration


def _extract_api_error_detail(response: requests.Response) -> str:
    """Safely parse a human-readable error message from a Gnani HTTP response."""
    try:
        payload = response.json()
    except ValueError:
        text = (response.text or "").strip()
        return text[:200] if text else f"HTTP {response.status_code}"

    if isinstance(payload, dict):
        detail = payload.get("detail")
        if isinstance(detail, dict):
            code = str(detail.get("error_code") or "").strip()
            msg = str(detail.get("message") or "").strip()
            if code and msg:
                return f"{code}: {msg}"
            if msg:
                return msg
        elif isinstance(detail, str) and detail.strip():
            return detail.strip()

        for key in ("message", "error", "error_message"):
            val = payload.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()

    return f"HTTP {response.status_code}"


class SpeechService:
    """Gnani Prisma REST speech-to-text service (UI-agnostic)."""

    def __init__(
        self,
        settings: Settings,
        *,
        http_session: Any | None = None,
    ) -> None:
        self._api_key = (settings.gnani_api_key or "").strip()
        self._endpoint_url = (
            getattr(settings, "gnani_stt_url", "") or DEFAULT_GNANI_STT_URL
        ).strip()
        self._model_name = (
            getattr(settings, "gnani_model", "") or DEFAULT_GNANI_MODEL
        ).strip()
        self._default_language = (
            getattr(settings, "gnani_language", "") or DEFAULT_GNANI_LANGUAGE
        ).strip()
        self._timeout_seconds = int(
            getattr(settings, "gnani_timeout_seconds", DEFAULT_GNANI_TIMEOUT_SECONDS)
            or DEFAULT_GNANI_TIMEOUT_SECONDS
        )
        self._session = http_session if http_session is not None else requests

    @property
    def is_configured(self) -> bool:
        """Return True when a non-empty Gnani API key is available."""
        return bool(self._api_key)

    @property
    def model_name(self) -> str:
        """Return the configured default Gnani Prisma STT model."""
        return self._model_name

    @property
    def default_language(self) -> str:
        """Return the configured default Gnani language code."""
        return self._default_language

    @property
    def endpoint_url(self) -> str:
        """Return the configured Gnani REST STT endpoint URL."""
        return self._endpoint_url

    @property
    def timeout_seconds(self) -> int:
        """Return the configured HTTP request timeout in seconds."""
        return self._timeout_seconds

    def validate_audio_bytes(
        self,
        filename: str,
        audio_bytes: bytes,
    ) -> tuple[str, str, float | None]:
        """Validate filename, extension, file size, and WAV duration (if WAV).

        Returns `(safe_filename, mime_type, wav_duration_seconds_or_none)`.
        """
        safe_name = _sanitize_audio_filename(filename)
        ext = Path(safe_name).suffix.lower()
        if ext not in AUDIO_MIME_TYPES:
            allowed_list = ", ".join(ext_item.lstrip(".").upper() for ext_item in ALLOWED_AUDIO_EXTENSIONS)
            raise SpeechValidationError(
                f"Unsupported audio format '{ext or 'unknown'}'. "
                f"Supported formats: {allowed_list}."
            )

        if not isinstance(audio_bytes, (bytes, bytearray)) or len(audio_bytes) == 0:
            raise SpeechValidationError("Audio input is empty. Please record or upload valid audio.")

        raw = bytes(audio_bytes)
        if len(raw) > MAX_AUDIO_SIZE_BYTES:
            size_mb = len(raw) / (1024 * 1024)
            limit_mb = MAX_AUDIO_SIZE_BYTES // (1024 * 1024)
            raise SpeechValidationError(
                f"Audio file is too large ({size_mb:.1f} MB). "
                f"Maximum allowed size is {limit_mb} MB."
            )

        duration: float | None = None
        if ext == ".wav":
            duration = _inspect_wav_duration(raw)

        return safe_name, AUDIO_MIME_TYPES[ext], duration

    def _resolve_model_and_language(
        self,
        model: str | None,
        language_code: str | None,
    ) -> tuple[str, str]:
        chosen_model = (model or self._model_name).strip() or DEFAULT_GNANI_MODEL
        if chosen_model not in SUPPORTED_GNANI_MODELS:
            raise SpeechValidationError(
                f"Unsupported Gnani model '{chosen_model}'. "
                f"Supported models: {', '.join(SUPPORTED_GNANI_MODELS)}."
            )

        chosen_lang = (language_code or self._default_language).strip() or DEFAULT_GNANI_LANGUAGE
        if chosen_lang not in SUPPORTED_GNANI_LANGUAGES:
            raise SpeechValidationError(
                f"Unsupported language code '{chosen_lang}'. "
                f"Supported codes: {', '.join(SUPPORTED_GNANI_LANGUAGES.keys())}."
            )

        if chosen_model == "prisma-v2.5" and chosen_lang == "indic-auto":
            raise SpeechValidationError(
                "Language auto-detection (`indic-auto`) requires `prisma-v3.0`. "
                "Select an explicit language code when using `prisma-v2.5`."
            )

        return chosen_model, chosen_lang

    def transcribe_bytes(
        self,
        filename: str,
        audio_bytes: bytes,
        *,
        language_code: str | None = None,
        model: str | None = None,
    ) -> TranscriptionResult:
        """Validate audio bytes and submit them to the Gnani Prisma `/stt/v3` endpoint."""
        if not self.is_configured:
            raise SpeechConfigurationError(
                "Gnani API key is not configured. Add `GNANI_API_KEY` to `.env` "
                "and restart the application to enable voice transcription."
            )

        endpoint = _validate_endpoint_url(self._endpoint_url)
        safe_name, mime_type, duration = self.validate_audio_bytes(filename, audio_bytes)
        chosen_model, chosen_lang = self._resolve_model_and_language(model, language_code)
        raw_bytes = bytes(audio_bytes)

        LOGGER.info(
            "Submitting audio to Gnani STT (model=%s, language=%s, size_bytes=%d)",
            chosen_model,
            chosen_lang,
            len(raw_bytes),
        )

        try:
            response = self._session.post(
                endpoint,
                headers={"X-API-Key-ID": self._api_key},
                files={"audio_file": (safe_name, io.BytesIO(raw_bytes), mime_type)},
                data={"model": chosen_model, "language_code": chosen_lang},
                timeout=self._timeout_seconds,
            )
        except requests.Timeout as exc:
            LOGGER.warning("Gnani STT request timed out after %ss.", self._timeout_seconds)
            raise SpeechProviderError(
                f"Gnani speech transcription timed out after {self._timeout_seconds}s. "
                "Please try a shorter clip (max 30 seconds) or retry."
            ) from exc
        except requests.RequestException as exc:
            LOGGER.warning("Gnani STT network error: %s", exc.__class__.__name__)
            raise SpeechProviderError(
                "Could not connect to the Gnani speech service. Check your internet "
                "connection and try again."
            ) from exc

        status_code = getattr(response, "status_code", 0)
        if status_code in (401, 403):
            LOGGER.warning("Gnani STT authentication failed (HTTP %s).", status_code)
            raise SpeechProviderError(
                "Gnani API authentication failed. Verify `GNANI_API_KEY` in `.env` "
                "and confirm Speech-to-Text access is active on your account."
            )
        if status_code == 429:
            LOGGER.warning("Gnani STT rate/quota limit reached (HTTP 429).")
            raise SpeechProviderError(
                "Gnani API rate limit or quota exceeded (self-serve plans allow 1 request/sec). "
                "Please wait briefly and try again."
            )
        if status_code in (400, 413, 415, 422):
            detail = _extract_api_error_detail(response)
            LOGGER.warning("Gnani STT validation error (HTTP %s): %s", status_code, detail)
            raise SpeechProviderError(f"Gnani rejected the audio request: {detail}")
        if status_code >= 500 or status_code < 200 or status_code >= 300:
            detail = _extract_api_error_detail(response)
            LOGGER.warning("Gnani STT upstream failure (HTTP %s): %s", status_code, detail)
            raise SpeechProviderError(
                f"Gnani speech service returned an error (HTTP {status_code}): {detail}"
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise SpeechProviderError(
                "Gnani speech service returned an invalid JSON response."
            ) from exc

        if not isinstance(payload, dict) or payload.get("success") is False:
            detail = _extract_api_error_detail(response)
            raise SpeechProviderError(
                f"Gnani speech transcription did not succeed: {detail}"
            )

        raw_transcript = payload.get("transcript")
        transcript = str(raw_transcript).strip() if raw_transcript is not None else ""
        detected_lang = payload.get("detected_language_code")
        request_id = payload.get("request_id")
        proc_time = payload.get("processing_time")

        return TranscriptionResult(
            transcript=transcript,
            model=str(payload.get("model") or chosen_model),
            language_code=chosen_lang,
            detected_language_code=str(detected_lang) if detected_lang else None,
            request_id=str(request_id) if request_id else None,
            filename=safe_name,
            file_size_bytes=len(raw_bytes),
            duration_seconds=duration,
            processing_time_seconds=(
                float(proc_time) if isinstance(proc_time, (int, float)) else None
            ),
        )

    def transcribe_file(
        self,
        audio_path: Path,
        *,
        language_code: str | None = None,
        model: str | None = None,
    ) -> TranscriptionResult:
        """Read a local audio file and transcribe it via Gnani Prisma STT."""
        if not self.is_configured:
            raise SpeechConfigurationError(
                "Gnani API key is not configured. Add `GNANI_API_KEY` to `.env` "
                "and restart the application to enable voice transcription."
            )

        if not isinstance(audio_path, Path):
            audio_path = Path(audio_path)

        if not audio_path.is_file():
            raise SpeechValidationError(f"Audio file not found: `{audio_path.name}`.")

        try:
            file_size = audio_path.stat().st_size
        except OSError as exc:
            raise SpeechValidationError(f"Could not inspect audio file `{audio_path.name}`.") from exc

        if file_size > MAX_AUDIO_SIZE_BYTES:
            size_mb = file_size / (1024 * 1024)
            limit_mb = MAX_AUDIO_SIZE_BYTES // (1024 * 1024)
            raise SpeechValidationError(
                f"Audio file is too large ({size_mb:.1f} MB). "
                f"Maximum allowed size is {limit_mb} MB."
            )

        try:
            audio_bytes = audio_path.read_bytes()
        except OSError as exc:
            raise SpeechValidationError(f"Could not read audio file `{audio_path.name}`.") from exc

        return self.transcribe_bytes(
            audio_path.name,
            audio_bytes,
            language_code=language_code,
            model=model,
        )

    def transcribe_audio(
        self,
        audio_path: Path,
        *,
        language_code: str | None = None,
        model: str | None = None,
    ) -> str:
        """Transcribe a local audio file and return the transcript text."""
        result = self.transcribe_file(
            audio_path,
            language_code=language_code,
            model=model,
        )
        return result.transcript
