"""Opt-in live external API integration tests (never executed in default runs).

Mocks in `tests/unit/` verify local application logic and validation, but cannot
prove live external API connectivity. Run these tests explicitly only when
authorized credentials and network access are available:

    NEXORA_RUN_LIVE_TESTS=1 pytest -m integration -v
"""

from __future__ import annotations

import io
import os
import struct
import wave

import pytest

from config.settings import Settings
from services.ai_service import AIService
from services.speech_service import SpeechService

_LIVE_ENABLED = os.getenv("NEXORA_RUN_LIVE_TESTS") == "1"

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not _LIVE_ENABLED,
        reason="Live API integration tests skipped unless NEXORA_RUN_LIVE_TESTS=1.",
    ),
]


def test_live_gemini_connectivity() -> None:
    settings = Settings.from_env()
    if not settings.has_gemini_key:
        pytest.skip("GEMINI_API_KEY is not configured in environment/.env.")
    ai = AIService(settings)
    reply = ai.send_message("Reply with one short word: OK")
    assert reply.text.strip()


def test_live_gnani_stt_connectivity() -> None:
    settings = Settings.from_env()
    if not settings.has_gnani_key:
        pytest.skip("GNANI_API_KEY is not configured in environment/.env.")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(struct.pack("<h", 0) * 16000)

    speech = SpeechService(settings)
    result = speech.transcribe_bytes("live_integration_probe.wav", buf.getvalue())
    assert result.request_id is not None
