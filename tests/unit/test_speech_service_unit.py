"""Modular pytest unit tests for Cycle 11 Gnani Prisma SpeechService."""

from __future__ import annotations

import io
import logging
from pathlib import Path
import struct
import wave

import pytest
import requests

from config.settings import Settings
from services.speech_service import (
    ALLOWED_AUDIO_EXTENSIONS,
    MAX_AUDIO_SIZE_BYTES,
    SUPPORTED_GNANI_LANGUAGES,
    SpeechConfigurationError,
    SpeechProviderError,
    SpeechService,
    SpeechValidationError,
)

pytestmark = pytest.mark.unit


def _make_wav_bytes(duration_seconds: float = 0.5, sample_rate: int = 16000) -> bytes:
    """Create deterministic synthetic 16-bit mono PCM WAV audio in memory."""
    buf = io.BytesIO()
    nframes = int(duration_seconds * sample_rate)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack("<h", 0) * nframes)
    return buf.getvalue()


class _FakeHTTPResponse:
    def __init__(self, status_code: int, payload: object = None, text: str = "") -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self) -> object:
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class _FakeHTTPSession:
    def __init__(self, outcome: object) -> None:
        self._outcome = outcome
        self.calls: list[dict[str, object]] = []

    def post(self, url: str, **kwargs: object) -> object:
        self.calls.append({"url": url, **kwargs})
        if isinstance(self._outcome, Exception):
            raise self._outcome
        return self._outcome


def _with_settings(base: Settings, **overrides: object) -> Settings:
    return type(base)(**{**base.__dict__, **overrides})


# A. Missing credentials
def test_missing_gnani_credentials_fail_without_http_request(
    isolated_settings: Settings,
    tmp_path: Path,
) -> None:
    session = _FakeHTTPSession(_FakeHTTPResponse(200, {"success": True, "transcript": "x"}))
    no_key_settings = _with_settings(isolated_settings, gnani_api_key="   ")
    service = SpeechService(no_key_settings, http_session=session)

    assert service.is_configured is False
    with pytest.raises(SpeechConfigurationError):
        service.transcribe_bytes("sample.wav", _make_wav_bytes())

    wav_file = tmp_path / "clip.wav"
    wav_file.write_bytes(_make_wav_bytes())
    with pytest.raises(SpeechConfigurationError):
        service.transcribe_file(wav_file)

    assert session.calls == []


# B. Endpoint validation
def test_endpoint_validation_https_localhost_and_invalid_urls(
    isolated_settings: Settings,
) -> None:
    # Valid HTTPS endpoint succeeds
    https_session = _FakeHTTPSession(
        _FakeHTTPResponse(200, {"success": True, "transcript": "ok", "request_id": "r-https"})
    )
    https_svc = SpeechService(
        _with_settings(isolated_settings, gnani_stt_url="https://api.vachana.ai/stt/v3"),
        http_session=https_session,
    )
    assert https_svc.transcribe_bytes("ok.wav", _make_wav_bytes()).request_id == "r-https"

    # Explicit localhost / 127.0.0.1 HTTP test URLs are supported
    for local_url in ("http://localhost:8080/stt/v3", "http://127.0.0.1:8080/stt/v3"):
        local_session = _FakeHTTPSession(
            _FakeHTTPResponse(200, {"success": True, "transcript": "local"})
        )
        local_svc = SpeechService(
            _with_settings(isolated_settings, gnani_stt_url=local_url),
            http_session=local_session,
        )
        assert local_svc.transcribe_bytes("ok.wav", _make_wav_bytes()).transcript == "local"

    # Non-localhost HTTP and malformed/unsupported schemes are rejected with no HTTP call
    for bad_url in ("http://example.com/stt/v3", "ftp://api.vachana.ai/stt", "not-a-url", "https://"):
        bad_session = _FakeHTTPSession(_FakeHTTPResponse(200, {"success": True}))
        bad_svc = SpeechService(
            _with_settings(isolated_settings, gnani_stt_url=bad_url),
            http_session=bad_session,
        )
        with pytest.raises(SpeechConfigurationError):
            bad_svc.transcribe_bytes("ok.wav", _make_wav_bytes())
        assert bad_session.calls == []


# C. Audio validation
def test_audio_validation_rejects_invalid_and_oversized_inputs(
    isolated_settings: Settings,
    tmp_path: Path,
) -> None:
    session = _FakeHTTPSession(_FakeHTTPResponse(200, {"success": True, "transcript": ""}))
    service = SpeechService(isolated_settings, http_session=session)

    # Empty, non-bytes, invalid/unsupported extensions
    with pytest.raises(SpeechValidationError):
        service.transcribe_bytes("clip.wav", b"")
    with pytest.raises(SpeechValidationError):
        service.transcribe_bytes("clip.wav", None)  # type: ignore[arg-type]
    with pytest.raises(SpeechValidationError):
        service.transcribe_bytes("document.txt", b"hello")
    with pytest.raises(SpeechValidationError):
        service.transcribe_bytes("no_extension", b"audio-bytes")
    with pytest.raises(SpeechValidationError):
        service.transcribe_bytes("..", b"audio-bytes")

    # Oversized audio (> 10 MB)
    with pytest.raises(SpeechValidationError):
        service.transcribe_bytes("huge.mp3", b"x" * (MAX_AUDIO_SIZE_BYTES + 1))

    # Invalid WAV header, zero-frame WAV, and > 30s WAV
    with pytest.raises(SpeechValidationError):
        service.transcribe_bytes("corrupt.wav", b"not-a-real-wav-header")
    with pytest.raises(SpeechValidationError):
        service.transcribe_bytes("zero.wav", _make_wav_bytes(duration_seconds=0.0))
    with pytest.raises(SpeechValidationError):
        service.transcribe_bytes(
            "too_long.wav", _make_wav_bytes(duration_seconds=31.0, sample_rate=8000)
        )

    # Missing file on disk and oversized file check via transcribe_file
    with pytest.raises(SpeechValidationError):
        service.transcribe_file(tmp_path / "does_not_exist.wav")

    assert session.calls == []


def test_supported_audio_formats_and_transcribe_file_succeed(
    isolated_settings: Settings,
    tmp_path: Path,
) -> None:
    for ext in ALLOWED_AUDIO_EXTENSIONS:
        raw = _make_wav_bytes(0.25) if ext == ".wav" else b"ID3-synthetic-audio"
        session = _FakeHTTPSession(
            _FakeHTTPResponse(
                200,
                {
                    "success": True,
                    "request_id": f"req-{ext.lstrip('.')}",
                    "transcript": "Hello NEXORA",
                    "detected_language_code": "en-IN",
                    "model": "prisma-v3.0",
                    "processing_time": 0.14,
                },
            )
        )
        service = SpeechService(isolated_settings, http_session=session)
        res = service.transcribe_bytes(f"../nested/voice{ext}", raw)
        assert res.transcript == "Hello NEXORA"
        assert res.filename == f"voice{ext}"
        assert res.detected_language_code == "en-IN"
        assert res.processing_time_seconds == 0.14

    disk_wav = tmp_path / "note.wav"
    disk_wav.write_bytes(_make_wav_bytes(0.3))
    file_session = _FakeHTTPSession(
        _FakeHTTPResponse(200, {"success": True, "transcript": "Disk transcript"})
    )
    file_svc = SpeechService(isolated_settings, http_session=file_session)
    assert file_svc.transcribe_audio(disk_wav) == "Disk transcript"


# D. Model and language validation
def test_model_and_language_validation(isolated_settings: Settings) -> None:
    session = _FakeHTTPSession(
        _FakeHTTPResponse(200, {"success": True, "transcript": "ok", "model": "prisma-v3.0"})
    )
    service = SpeechService(isolated_settings, http_session=session)
    wav = _make_wav_bytes(0.2)

    # Valid prisma-v3.0 with auto and explicit supported language codes
    for lang_code in ("indic-auto", "en-IN", "hi-IN"):
        assert lang_code in SUPPORTED_GNANI_LANGUAGES
        res = service.transcribe_bytes("clip.wav", wav, model="prisma-v3.0", language_code=lang_code)
        assert res.language_code == lang_code

    # Valid prisma-v2.5 with explicit language succeeds
    v25_res = service.transcribe_bytes("clip.wav", wav, model="prisma-v2.5", language_code="en-IN")
    assert v25_res.language_code == "en-IN"

    # Invalid model, invalid language, and prisma-v2.5 + indic-auto rejected cleanly
    with pytest.raises(SpeechValidationError):
        service.transcribe_bytes("clip.wav", wav, model="prisma-v9.9", language_code="en-IN")
    with pytest.raises(SpeechValidationError):
        service.transcribe_bytes("clip.wav", wav, model="prisma-v3.0", language_code="zz-ZZ")
    with pytest.raises(SpeechValidationError):
        service.transcribe_bytes("clip.wav", wav, model="prisma-v2.5", language_code="indic-auto")


# E. Mocked HTTP error & response handling
@pytest.mark.parametrize(
    ("outcome", "expected_fragment"),
    [
        (requests.Timeout("read timed out"), "timed out"),
        (requests.ConnectionError("dns failure"), "could not connect"),
        (_FakeHTTPResponse(401, {"detail": {"error_code": "INVALID_API_KEY", "message": "Unauthorized"}}), "authentication failed"),
        (_FakeHTTPResponse(403, {"detail": "Forbidden"}), "authentication failed"),
        (_FakeHTTPResponse(429, {"message": "Too many requests"}), "rate limit"),
        (_FakeHTTPResponse(400, {"detail": {"error_code": "BAD_AUDIO", "message": "Invalid codec"}}), "BAD_AUDIO: Invalid codec"),
        (_FakeHTTPResponse(413, {"detail": "Payload too large"}), "Payload too large"),
        (_FakeHTTPResponse(415, {"error": "Unsupported media type"}), "Unsupported media type"),
        (_FakeHTTPResponse(422, {"message": "Validation failed"}), "Validation failed"),
        (_FakeHTTPResponse(500, {"message": "Internal error"}), "HTTP 500"),
        (_FakeHTTPResponse(503, text="Service unavailable"), "HTTP 503"),
        (_FakeHTTPResponse(200, ValueError("bad json"), text="{corrupt"), "invalid json"),
        (_FakeHTTPResponse(200, {"success": False, "message": "Decoding failed"}), "Decoding failed"),
    ],
)
def test_http_errors_timeouts_and_malformed_responses_with_mocked_session(
    isolated_settings: Settings,
    outcome: object,
    expected_fragment: str,
) -> None:
    session = _FakeHTTPSession(outcome)
    service = SpeechService(isolated_settings, http_session=session)
    with pytest.raises(SpeechProviderError) as exc_info:
        service.transcribe_bytes("clip.wav", _make_wav_bytes(0.2))
    assert expected_fragment.lower() in str(exc_info.value).lower()


def test_http_200_empty_transcript_returns_empty_string_result(
    isolated_settings: Settings,
) -> None:
    session = _FakeHTTPSession(
        _FakeHTTPResponse(200, {"success": True, "request_id": "req-silent", "transcript": ""})
    )
    service = SpeechService(isolated_settings, http_session=session)
    result = service.transcribe_bytes("silent.wav", _make_wav_bytes(0.2))
    assert result.transcript == ""
    assert result.request_id == "req-silent"


# F. Credential protection
def test_gnani_credentials_never_appear_in_errors_repr_or_logs(
    isolated_settings: Settings,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_key = "gnani-super-secret-unit-key-987654"
    sec_settings = _with_settings(isolated_settings, gnani_api_key=secret_key)
    assert secret_key not in repr(sec_settings)
    assert sec_settings.safe_summary()["gnani_api_key"] == "Configured"

    caplog.set_level(logging.INFO, logger="nexora.services.speech")
    session = _FakeHTTPSession(
        _FakeHTTPResponse(
            401,
            {"detail": {"error_code": "INVALID_API_KEY", "message": "Unauthorized"}},
        )
    )
    service = SpeechService(sec_settings, http_session=session)
    with pytest.raises(SpeechProviderError) as exc_info:
        service.transcribe_bytes("secret_check.wav", _make_wav_bytes(0.2))

    err_text = str(exc_info.value)
    assert secret_key not in err_text
    assert "X-API-Key-ID" not in err_text
    assert secret_key not in caplog.text
    assert "X-API-Key-ID" not in caplog.text
    assert session.calls[0]["headers"] == {"X-API-Key-ID": secret_key}
