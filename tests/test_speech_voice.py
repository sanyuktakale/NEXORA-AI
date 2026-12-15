"""Automated tests for Cycle 11 Gnani Prisma SpeechService and Voice Assistant UI."""

from __future__ import annotations

import io
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave

import requests
from streamlit.testing.v1 import AppTest

from components.navigation import NAV_STATE_KEY
from components.pages.ai_chat import CHAT_HISTORY_KEY
from components.pages.auth import AUTH_SESSION_TOKEN_KEY
from components.pages.voice_assistant import (
    VOICE_AI_RESPONSE_KEY,
    VOICE_META_KEY,
    VOICE_STT_ERROR_KEY,
    VOICE_TRANSCRIPT_KEY,
)
from config.settings import PROJECT_ROOT, Settings, reset_settings_cache
from database.sqlite_manager import SQLiteManager
from services.ai_service import AIProviderError, ChatResponse
from services.auth_service import AuthService
from services.rag_service import RAGResult, RAGRetrievalError, RAGSource
from services.speech_service import (
    ALLOWED_AUDIO_EXTENSIONS,
    MAX_AUDIO_SIZE_BYTES,
    SpeechConfigurationError,
    SpeechProviderError,
    SpeechService,
    SpeechValidationError,
    TranscriptionResult,
)
from services.workspace_service import WorkspaceStatus


def _make_wav_bytes(duration_seconds: float = 0.5, sample_rate: int = 16000) -> bytes:
    """Build valid 16-bit mono PCM WAV bytes in memory."""
    buf = io.BytesIO()
    nframes = int(duration_seconds * sample_rate)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack("<h", 0) * nframes)
    return buf.getvalue()


def _make_settings(**overrides: object) -> Settings:
    """Construct isolated Settings for unit tests without touching real .env."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        defaults: dict[str, object] = {
            "app_name": "NEXORA AI",
            "app_env": "test",
            "app_port": 8501,
            "data_dir": tmp / "data",
            "assets_dir": tmp / "assets",
            "sqlite_db_path": tmp / "data" / "nexora.db",
            "chroma_db_path": tmp / "chroma_db",
            "gemini_api_key": "fake-gemini-test-key",
            "gnani_api_key": "fake-gnani-test-key",
        }
        defaults.update(overrides)
        return Settings(**defaults)  # type: ignore[arg-type]


class _FakeResponse:
    def __init__(self, status_code: int, payload: object = None, text: str = "") -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self) -> object:
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class _FakeSession:
    def __init__(self, outcome: object) -> None:
        self.outcome = outcome
        self.calls: list[dict[str, object]] = []

    def post(self, url: str, **kwargs: object) -> object:
        self.calls.append({"url": url, **kwargs})
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


class _FakeUploadedAudio:
    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data
        self.size = len(data)

    def getvalue(self) -> bytes:
        return self._data


class _FakeAIService:
    def __init__(self, reply_text: str = "Gemini reply", error: Exception | None = None) -> None:
        self.is_configured = True
        self.model_name = "gemini-2.5-flash"
        self.calls: list[str] = []
        self._reply_text = reply_text
        self._error = error

    def send_message(self, message: str, history: object = None) -> ChatResponse:
        self.calls.append(message)
        if self._error is not None:
            raise self._error
        return ChatResponse(text=self._reply_text, model=self.model_name)


class _FakeRAGService:
    def __init__(self, result: RAGResult | None = None, error: Exception | None = None) -> None:
        self.default_top_k = 5
        self.calls: list[dict[str, object]] = []
        self._result = result
        self._error = error
        self.docs = [
            type("Doc", (), {"id": 42, "filename": "study_guide.pdf"})(),
        ]

    def list_indexed_documents(self, workspace_id: int) -> list[object]:
        return list(self.docs)

    def ask_question(
        self,
        workspace_id: int,
        question: str,
        *,
        document_id: int | None = None,
        top_k: int | None = None,
    ) -> RAGResult:
        self.calls.append(
            {
                "workspace_id": workspace_id,
                "question": question,
                "document_id": document_id,
                "top_k": top_k,
            }
        )
        if self._error is not None:
            raise self._error
        assert self._result is not None
        return self._result


class TestSpeechService(unittest.TestCase):
    """Unit tests for pure-Python Gnani Prisma SpeechService."""

    def test_speech_service_does_not_import_streamlit(self) -> None:
        script = (
            "import sys; "
            "from services import speech_service; "
            "assert 'streamlit' not in sys.modules"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_missing_api_key_raises_configuration_error(self) -> None:
        service = SpeechService(_make_settings(gnani_api_key=""))
        self.assertFalse(service.is_configured)
        with self.assertRaises(SpeechConfigurationError):
            service.transcribe_bytes("clip.wav", _make_wav_bytes())

    def test_invalid_endpoint_url_rejected(self) -> None:
        service = SpeechService(_make_settings(gnani_stt_url="http://example.com/stt"))
        with self.assertRaises(SpeechConfigurationError):
            service.transcribe_bytes("clip.wav", _make_wav_bytes())

    def test_supported_audio_formats_accepted_and_sent(self) -> None:
        for ext in ALLOWED_AUDIO_EXTENSIONS:
            payload = _make_wav_bytes(0.25) if ext == ".wav" else b"ID3dummy-audio-bytes"
            session = _FakeSession(
                _FakeResponse(
                    200,
                    {
                        "success": True,
                        "request_id": "req-123",
                        "transcript": "Hello from Gnani",
                        "detected_language_code": "en-IN",
                        "model": "prisma-v3.0",
                        "processing_time": 0.18,
                    },
                )
            )
            service = SpeechService(_make_settings(), http_session=session)
            result = service.transcribe_bytes(f"../unsafe/sample{ext}", payload)

            self.assertEqual(result.transcript, "Hello from Gnani")
            self.assertEqual(result.detected_language_code, "en-IN")
            self.assertEqual(result.request_id, "req-123")
            self.assertEqual(result.filename, f"sample{ext}")
            self.assertEqual(len(session.calls), 1)
            sent_headers = session.calls[0]["headers"]
            self.assertEqual(sent_headers["X-API-Key-ID"], "fake-gnani-test-key")
            self.assertEqual(
                session.calls[0]["data"],
                {"model": "prisma-v3.0", "language_code": "indic-auto"},
            )

    def test_unsupported_audio_format_and_empty_audio_rejected(self) -> None:
        service = SpeechService(_make_settings())
        with self.assertRaises(SpeechValidationError):
            service.transcribe_bytes("notes.txt", b"hello")
        with self.assertRaises(SpeechValidationError):
            service.transcribe_bytes("clip.wav", b"")
        with self.assertRaises(SpeechValidationError):
            service.transcribe_bytes("clip.wav", b"not-a-valid-wav")
        with self.assertRaises(SpeechValidationError):
            service.transcribe_bytes("empty.wav", _make_wav_bytes(duration_seconds=0.0))

    def test_oversized_and_overduration_audio_rejected(self) -> None:
        service = SpeechService(_make_settings())
        too_big = b"x" * (MAX_AUDIO_SIZE_BYTES + 1)
        with self.assertRaises(SpeechValidationError):
            service.transcribe_bytes("large.mp3", too_big)

        over_30s_wav = _make_wav_bytes(duration_seconds=31.0, sample_rate=8000)
        with self.assertRaises(SpeechValidationError):
            service.transcribe_bytes("long.wav", over_30s_wav)

    def test_prisma_v25_rejects_indic_auto(self) -> None:
        service = SpeechService(_make_settings())
        with self.assertRaises(SpeechValidationError):
            service.transcribe_bytes(
                "clip.wav",
                _make_wav_bytes(),
                model="prisma-v2.5",
                language_code="indic-auto",
            )

    def test_api_failures_and_timeouts_do_not_leak_credentials(self) -> None:
        secret = "super-secret-gnani-token-999"
        settings = _make_settings(gnani_api_key=secret)

        # HTTP 401 invalid credentials
        svc_401 = SpeechService(
            settings,
            http_session=_FakeSession(
                _FakeResponse(
                    401,
                    {"detail": {"error_code": "INVALID_API_KEY", "message": "Unauthorized"}},
                )
            ),
        )
        with self.assertRaises(SpeechProviderError) as ctx_401:
            svc_401.transcribe_bytes("clip.wav", _make_wav_bytes())
        self.assertIn("authentication failed", str(ctx_401.exception).lower())
        self.assertNotIn(secret, str(ctx_401.exception))

        # HTTP 429 rate/quota limit
        svc_429 = SpeechService(settings, http_session=_FakeSession(_FakeResponse(429, {})))
        with self.assertRaises(SpeechProviderError) as ctx_429:
            svc_429.transcribe_bytes("clip.wav", _make_wav_bytes())
        self.assertIn("rate limit", str(ctx_429.exception).lower())

        # HTTP 500 upstream failure
        svc_500 = SpeechService(
            settings,
            http_session=_FakeSession(_FakeResponse(500, {"message": "Upstream down"})),
        )
        with self.assertRaises(SpeechProviderError):
            svc_500.transcribe_bytes("clip.wav", _make_wav_bytes())

        # Timeout & connection error
        svc_timeout = SpeechService(
            settings,
            http_session=_FakeSession(requests.Timeout("timed out")),
        )
        with self.assertRaises(SpeechProviderError) as ctx_timeout:
            svc_timeout.transcribe_bytes("clip.wav", _make_wav_bytes())
        self.assertIn("timed out", str(ctx_timeout.exception).lower())

        svc_conn = SpeechService(
            settings,
            http_session=_FakeSession(requests.ConnectionError("dns failure")),
        )
        with self.assertRaises(SpeechProviderError):
            svc_conn.transcribe_bytes("clip.wav", _make_wav_bytes())

        # Settings repr & safe_summary never leak secret
        self.assertNotIn(secret, repr(settings))
        self.assertEqual(settings.safe_summary()["gnani_api_key"], "Configured")

    def test_transcribe_file_and_backward_compatible_transcribe_audio(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "voice.wav"
            wav_path.write_bytes(_make_wav_bytes(0.3))
            session = _FakeSession(
                _FakeResponse(200, {"success": True, "transcript": "Saved audio note"})
            )
            service = SpeechService(_make_settings(), http_session=session)
            text = service.transcribe_audio(wav_path)
            self.assertEqual(text, "Saved audio note")

            with self.assertRaises(SpeechValidationError):
                service.transcribe_file(Path(tmpdir) / "missing.wav")


class TestVoiceAssistantUI(unittest.TestCase):
    """Streamlit AppTest suite for Voice Assistant workflow via app.py."""

    @staticmethod
    def _isolated_env(tmpdir: str, **overrides: str) -> dict[str, str]:
        tmp = Path(tmpdir)
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in {"GEMINI_API_KEY", "GNANI_API_KEY", "SQLITE_DB_PATH", "CHROMA_DB_PATH"}
        }
        env["SQLITE_DB_PATH"] = str(tmp / "voice_test.db")
        env["CHROMA_DB_PATH"] = str(tmp / "voice_chroma")
        env["GEMINI_API_KEY"] = "fake-gemini-key"
        env["GNANI_API_KEY"] = "fake-gnani-key"
        env.update(overrides)
        return env

    @staticmethod
    def _auth_token(env: dict[str, str]) -> str:
        mgr = SQLiteManager(Path(env["SQLITE_DB_PATH"]))
        mgr.initialize_database()
        auth = AuthService(mgr)
        auth.register_user("voiceuser", "voice@example.com", "VoicePass123!")
        return auth.login("voiceuser", "VoicePass123!").token

    def test_transcription_review_edit_and_send_to_gemini_chat(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            env = self._isolated_env(tmpdir)
            ai_calls: list[str] = []

            def fake_send_message(_self: object, message: str, history: object = None) -> ChatResponse:
                ai_calls.append(message)
                return ChatResponse(
                    text="A Python list is a mutable ordered collection.",
                    model="gemini-2.5-flash",
                )

            with (
                patch.dict(os.environ, env, clear=True),
                patch("config.settings.load_dotenv"),
                patch("services.ai_service.AIService.send_message", new=fake_send_message),
            ):
                reset_settings_cache()
                token = self._auth_token(env)
                at = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
                at.session_state[AUTH_SESSION_TOKEN_KEY] = token
                at.session_state[NAV_STATE_KEY] = "Voice Assistant"
                at.run(timeout=10)
                self.assertFalse(at.exception)
                self.assertEqual(len(at.error), 0)

                # Populate transcription as Gnani STT would before user review/submission
                at.session_state[VOICE_TRANSCRIPT_KEY] = "Explain python lists"
                at.session_state[VOICE_META_KEY] = {
                    "filename": "clip.wav",
                    "model": "prisma-v3.0",
                    "language_code": "indic-auto",
                    "detected_language_code": "en-IN",
                    "request_id": "req-ui-1",
                }
                at.run(timeout=10)
                self.assertEqual(ai_calls, [])
                self.assertEqual(at.text_area[0].value, "Explain python lists")

                # User corrects the transcription before submitting
                at.text_area[0].set_value("Explain Python lists with one short example.").run(
                    timeout=10
                )
                send_btn = next(b for b in at.button if b.key == "voice_send_ai_btn")
                send_btn.click().run(timeout=10)

                self.assertFalse(at.exception)
                self.assertEqual(len(at.error), 0)
                self.assertEqual(ai_calls, ["Explain Python lists with one short example."])
                markdown_text = "\n".join(m.value for m in at.markdown)
                self.assertIn("A Python list is a mutable ordered collection.", markdown_text)
                reset_settings_cache()

    def test_voice_assistant_rag_dispatch_and_text_fallback_without_gnani_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            env = self._isolated_env(tmpdir, GNANI_API_KEY="")
            rag_calls: list[dict[str, object]] = []
            dummy_docs = [type("Doc", (), {"id": 42, "filename": "study_guide.pdf"})()]

            def fake_ask_question(
                _self: object,
                workspace_id: int,
                question: str,
                *,
                user_id: int | None = None,
                document_id: int | None = None,
                top_k: int | None = None,
            ) -> RAGResult:
                rag_calls.append({"workspace_id": workspace_id, "question": question})
                return RAGResult(
                    question=question,
                    answer="The study guide covers vector indexing.",
                    sources=[
                        RAGSource(
                            source_number=1,
                            chunk_id="doc_42_p2_c0",
                            document_id=42,
                            document_uid="doc_42",
                            filename="study_guide.pdf",
                            page_number=2,
                            chunk_index=0,
                            similarity_score=0.88,
                            snippet="Vector indexing stores embeddings in ChromaDB.",
                            text="Vector indexing stores embeddings in ChromaDB.",
                            char_count=46,
                            embedding_model="all-MiniLM-L6-v2",
                        ),
                    ],
                    scope_type="workspace",
                    scope_label="All Indexed Documents",
                    scoped_document_ids=[42],
                    scoped_document_uids=["doc_42"],
                    top_k=5,
                    retrieved_count=1,
                    context_char_count=46,
                    model="gemini-2.5-flash",
                    has_context=True,
                    insufficient_context=False,
                )

            with (
                patch.dict(os.environ, env, clear=True),
                patch("config.settings.load_dotenv"),
                patch(
                    "services.rag_service.RAGService.list_indexed_documents",
                    return_value=dummy_docs,
                ),
                patch("services.rag_service.RAGService.ask_question", new=fake_ask_question),
            ):
                reset_settings_cache()
                token = self._auth_token(env)
                at = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
                at.session_state[AUTH_SESSION_TOKEN_KEY] = token
                at.session_state[NAV_STATE_KEY] = "Voice Assistant"
                at.run(timeout=10)
                self.assertFalse(at.exception)
                self.assertEqual(len(at.error), 0)

                transcribe_btn = next(b for b in at.button if b.key == "voice_transcribe_btn")
                self.assertTrue(transcribe_btn.disabled)

                # Text-input fallback works without Gnani key
                at.text_area[0].set_value("What is inside my study guide?").run(timeout=10)
                target_radio = next(r for r in at.radio if r.key == "voice_target_mode")
                target_radio.set_value("Ask My Documents (RAG)").run(timeout=10)
                send_btn = next(b for b in at.button if b.key == "voice_send_ai_btn")
                send_btn.click().run(timeout=10)

                self.assertFalse(at.exception)
                self.assertEqual(len(at.error), 0)
                self.assertEqual(len(rag_calls), 1)
                self.assertEqual(rag_calls[0]["question"], "What is inside my study guide?")
                markdown_text = "\n".join(m.value for m in at.markdown)
                self.assertIn("The study guide covers vector indexing.", markdown_text)
                self.assertIn("study_guide.pdf", markdown_text)
                self.assertIn("doc_42_p2_c0", markdown_text)

                clear_btn = next(b for b in at.button if b.key == "voice_clear_btn")
                clear_btn.click().run(timeout=10)
                self.assertEqual(at.text_area[0].value, "")
                self.assertNotIn(VOICE_AI_RESPONSE_KEY, at.session_state)
                reset_settings_cache()

    def test_voice_assistant_error_states_clear_stale_responses(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            env = self._isolated_env(tmpdir)

            def failing_ai(_self: object, message: str, history: object = None) -> ChatResponse:
                raise AIProviderError("Gemini service unavailable")

            with (
                patch.dict(os.environ, env, clear=True),
                patch("config.settings.load_dotenv"),
                patch("services.ai_service.AIService.send_message", new=failing_ai),
            ):
                reset_settings_cache()
                token = self._auth_token(env)
                at = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
                at.session_state[AUTH_SESSION_TOKEN_KEY] = token
                at.session_state[NAV_STATE_KEY] = "Voice Assistant"
                at.session_state[VOICE_AI_RESPONSE_KEY] = {
                    "mode": "General AI Chat (Gemini)",
                    "prompt": "Old prompt",
                    "answer": "Stale answer",
                    "model": "gemini-2.5-flash",
                    "rag_result": None,
                }
                at.run(timeout=10)
                self.assertFalse(at.exception)
                self.assertEqual(len(at.error), 0)

                # Submitting empty prompt clears stale response and shows single validation error
                send_btn = next(b for b in at.button if b.key == "voice_send_ai_btn")
                send_btn.click().run(timeout=10)
                self.assertEqual(len(at.error), 1)
                self.assertNotIn("Stale answer", "\n".join(m.value for m in at.markdown))

                # Submitting prompt when AI fails renders single clean error
                at.text_area[0].set_value("Hello?").run(timeout=10)
                send_btn = next(b for b in at.button if b.key == "voice_send_ai_btn")
                send_btn.click().run(timeout=10)
                self.assertEqual(len(at.error), 1)
                self.assertIn("Gemini service unavailable", at.error[0].value)
                reset_settings_cache()

    def test_transcribe_button_success_then_failure_clears_stale_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            env = self._isolated_env(tmpdir)
            wav_bytes = _make_wav_bytes(0.4)
            current_upload: list[object] = [_FakeUploadedAudio("first.wav", wav_bytes)]
            should_fail = [False]
            chat_history_snapshot = [{"role": "user", "content": "Keep unrelated chat"}]

            def fake_file_uploader(*_args: object, **_kwargs: object) -> object:
                return current_upload[0]

            def fake_transcribe_bytes(
                _self: object,
                filename: str,
                audio_bytes: bytes,
                *,
                language_code: str | None = None,
                model: str | None = None,
            ) -> TranscriptionResult:
                if should_fail[0]:
                    raise SpeechProviderError("Gnani STT request timed out after 30s.")
                return TranscriptionResult(
                    transcript="First clip transcript",
                    model=model or "prisma-v3.0",
                    language_code=language_code or "indic-auto",
                    detected_language_code="en-IN",
                    request_id="req-first-1",
                    filename=filename,
                    file_size_bytes=len(audio_bytes),
                    duration_seconds=0.4,
                    processing_time_seconds=0.12,
                )

            with (
                patch.dict(os.environ, env, clear=True),
                patch("config.settings.load_dotenv"),
                patch("streamlit.file_uploader", side_effect=fake_file_uploader),
                patch(
                    "services.speech_service.SpeechService.transcribe_bytes",
                    new=fake_transcribe_bytes,
                ),
            ):
                reset_settings_cache()
                token = self._auth_token(env)
                at = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
                at.session_state[AUTH_SESSION_TOKEN_KEY] = token
                at.session_state[NAV_STATE_KEY] = "Voice Assistant"
                at.session_state[CHAT_HISTORY_KEY] = list(chat_history_snapshot)
                at.run(timeout=10)
                self.assertFalse(at.exception)
                self.assertEqual(len(at.error), 0)

                # First transcription succeeds when clicking the actual Transcribe Audio button.
                transcribe_btn = next(b for b in at.button if b.key == "voice_transcribe_btn")
                self.assertFalse(transcribe_btn.disabled)
                transcribe_btn.click().run(timeout=10)

                self.assertFalse(at.exception)
                self.assertEqual(len(at.error), 0)
                self.assertEqual(at.text_area[0].value, "First clip transcript")
                self.assertIn(VOICE_META_KEY, at.session_state)
                self.assertEqual(at.session_state[VOICE_META_KEY]["filename"], "first.wav")
                self.assertEqual(at.session_state[VOICE_META_KEY]["request_id"], "req-first-1")
                captions_after_first = "\n".join(c.value for c in at.caption)
                self.assertIn("first.wav", captions_after_first)
                self.assertIn("req-first-1", captions_after_first)

                # Second upload fails: previous metadata must be cleared and error displayed.
                current_upload[0] = _FakeUploadedAudio("second_fail.wav", wav_bytes)
                should_fail[0] = True
                transcribe_btn = next(b for b in at.button if b.key == "voice_transcribe_btn")
                transcribe_btn.click().run(timeout=10)

                self.assertFalse(at.exception)
                self.assertNotIn(VOICE_META_KEY, at.session_state)
                self.assertIn(VOICE_STT_ERROR_KEY, at.session_state)
                self.assertEqual(len(at.error), 1)
                self.assertIn("Gnani STT request timed out after 30s.", at.error[0].value)

                captions_after_second = "\n".join(c.value for c in at.caption)
                self.assertNotIn("req-first-1", captions_after_second)
                self.assertNotIn("Source: `first.wav`", captions_after_second)
                self.assertIn("Latest transcription attempt failed", captions_after_second)
                # Unrelated AI Chat session history remains intact.
                self.assertEqual(at.session_state[CHAT_HISTORY_KEY], chat_history_snapshot)
                reset_settings_cache()

    def test_no_api_credentials_committed_in_env_example_or_repo(self) -> None:
        env_example = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
        gnani_stt_lines = [
            line.strip()
            for line in env_example.splitlines()
            if line.strip().startswith("GNANI_STT_URL=")
        ]
        self.assertEqual(gnani_stt_lines, ["GNANI_STT_URL="])
        for line in env_example.splitlines():
            if line.strip().startswith("GNANI_API_KEY="):
                self.assertEqual(line.strip(), "GNANI_API_KEY=")
            if line.strip().startswith("GEMINI_API_KEY="):
                self.assertEqual(line.strip(), "GEMINI_API_KEY=")


if __name__ == "__main__":
    unittest.main()
