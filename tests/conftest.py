"""Shared pytest fixtures for isolated NEXORA AI unit tests (Cycle 15).

All fixtures isolate filesystem storage (`tmp_path`), SQLite databases,
ChromaDB directories, environment variables, and fake external API doubles so
tests never depend on real user data, `.env` secrets, or paid network calls.
"""

from __future__ import annotations

import io
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
import pytest

from config.settings import Settings, reset_settings_cache
from database.sqlite_manager import SQLiteManager
from database.vector_store import VectorStoreManager
from services.auth_service import AuthService
from services.embedding_service import DEFAULT_EMBEDDING_DIMENSION, DEFAULT_EMBEDDING_MODEL
from services.workspace_service import WorkspaceService


class _DeterministicKeywordEmbedModel:
    """Fast, offline 384-D normalized embedding model double for repeatable unit tests."""

    def get_sentence_embedding_dimension(self) -> int:
        return DEFAULT_EMBEDDING_DIMENSION

    def encode(
        self,
        texts: list[str],
        *,
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * DEFAULT_EMBEDDING_DIMENSION
            lower = text.lower()
            if any(tok in lower for tok in ("chromadb", "vector", "embedding", "index")):
                vec[0] = 10.0
            if any(tok in lower for tok in ("sqlite", "database", "notes", "auth", "scrypt")):
                vec[1] = 10.0
            if any(tok in lower for tok in ("python", "grammar", "summary", "action")):
                vec[2] = 10.0
            if any(tok in lower for tok in ("apollo", "confidential", "secret")):
                vec[3] = 10.0
            vec[4] = 0.25
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


class FakeModelsAPI:
    """Recorded fake `google.genai.Client.models` supporting scripted replies & errors."""

    def __init__(
        self,
        *,
        replies: list[str] | None = None,
        errors: list[Exception] | None = None,
        available_models: list[str] | None = None,
    ) -> None:
        self._replies = list(replies or [])
        self._errors = list(errors or [])
        self._available_models = list(available_models or [])
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, *, model: str, contents: Any, config: Any) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self._errors:
            raise self._errors.pop(0)
        text = self._replies.pop(0) if self._replies else "Mocked Gemini response."
        return SimpleNamespace(text=text)

    def list(self) -> list[Any]:
        return [
            SimpleNamespace(name=f"models/{name}", supported_actions=["generateContent"])
            for name in self._available_models
        ]


class FakeGenAIClient:
    """Drop-in fake Gemini client injected into `AIService`."""

    def __init__(
        self,
        *,
        replies: list[str] | None = None,
        errors: list[Exception] | None = None,
        available_models: list[str] | None = None,
    ) -> None:
        self.models = FakeModelsAPI(
            replies=replies,
            errors=errors,
            available_models=available_models,
        )


@pytest.fixture
def isolated_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    """Construct isolated `Settings` rooted in `tmp_path` without reading project `.env`."""
    reset_settings_cache()
    for env_key in (
        "APP_NAME",
        "APP_ENV",
        "APP_PORT",
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "GNANI_API_KEY",
        "GNANI_STT_URL",
        "GNANI_MODEL",
        "GNANI_LANGUAGE",
        "GNANI_TIMEOUT_SECONDS",
        "AUTH_SECRET_KEY",
        "AUTH_SESSION_TTL_SECONDS",
        "SQLITE_DB_PATH",
        "CHROMA_DB_PATH",
        "EMBEDDING_MODEL",
        "CHUNK_SIZE",
        "CHUNK_OVERLAP",
        "RAG_TOP_K",
        "SEARCH_TOP_K",
    ):
        monkeypatch.delenv(env_key, raising=False)

    data_dir = tmp_path / "data"
    assets_dir = tmp_path / "assets"
    data_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)
    return Settings(
        app_name="NEXORA AI",
        app_env="test",
        app_port=8501,
        data_dir=data_dir,
        assets_dir=assets_dir,
        sqlite_db_path=data_dir / "test_nexora.db",
        chroma_db_path=tmp_path / "test_chroma_db",
        embedding_model=DEFAULT_EMBEDDING_MODEL,
        chunk_size=240,
        chunk_overlap=40,
        rag_top_k=5,
        search_top_k=5,
        gemini_api_key="fake-gemini-unit-test-key",
        gnani_api_key="fake-gnani-unit-test-key",
        auth_secret_key="fake-auth-unit-test-secret-32-bytes",
    )


@pytest.fixture
def sqlite_manager(isolated_settings: Settings) -> SQLiteManager:
    """Return an initialized isolated SQLiteManager inside `tmp_path`."""
    mgr = SQLiteManager(isolated_settings.sqlite_db_path)
    mgr.initialize_database()
    return mgr


@pytest.fixture
def vector_store(isolated_settings: Settings) -> VectorStoreManager:
    """Return an isolated persistent ChromaDB VectorStoreManager inside `tmp_path`."""
    return VectorStoreManager(isolated_settings.chroma_db_path)


@pytest.fixture
def workspace_service(isolated_settings: Settings) -> WorkspaceService:
    """Return a WorkspaceService bound to isolated `tmp_path` storage."""
    svc = WorkspaceService(isolated_settings)
    svc.initialize_storage()
    return svc


@pytest.fixture
def authenticated_users(
    sqlite_manager: SQLiteManager,
    isolated_settings: Settings,
) -> dict[str, Any]:
    """Create two isolated users (`alice`, `bob`) with separate SQLite workspaces."""
    auth = AuthService(
        sqlite_manager,
        session_secret=isolated_settings.auth_secret_key,
        session_ttl_seconds=3600,
    )
    alice = auth.register_user(
        "alice", "alice@example.com", "AlicePass123!", display_name="Alice"
    )
    bob = auth.register_user(
        "bob", "bob@example.com", "BobPass123!", display_name="Bob"
    )
    ws_alice = sqlite_manager.ensure_user_workspace(alice.id, name="Alice's Workspace")
    ws_bob = sqlite_manager.ensure_user_workspace(bob.id, name="Bob's Workspace")
    return {
        "auth": auth,
        "alice": alice,
        "bob": bob,
        "ws_alice": ws_alice,
        "ws_bob": ws_bob,
    }


@pytest.fixture
def fake_embedding_model() -> _DeterministicKeywordEmbedModel:
    """Provide an offline deterministic embedding model double."""
    return _DeterministicKeywordEmbedModel()


@pytest.fixture
def fake_gemini_client_factory() -> Callable[..., FakeGenAIClient]:
    """Factory returning a configurable fake Gemini client without network calls."""

    def _factory(
        *,
        replies: list[str] | None = None,
        errors: list[Exception] | None = None,
        available_models: list[str] | None = None,
    ) -> FakeGenAIClient:
        return FakeGenAIClient(
            replies=replies,
            errors=errors,
            available_models=available_models,
        )

    return _factory


@pytest.fixture
def sample_pdf_factory() -> Callable[[list[str]], bytes]:
    """Build valid multi-page or blank-page PDF bytes cleanly in memory using `pypdf`."""

    def _build(page_texts: list[str]) -> bytes:
        writer = PdfWriter()
        if not page_texts:
            writer.add_blank_page(width=400, height=400)
        for text in page_texts:
            page = writer.add_blank_page(width=400, height=400)
            if text:
                font = DictionaryObject(
                    {
                        NameObject("/Type"): NameObject("/Font"),
                        NameObject("/Subtype"): NameObject("/Type1"),
                        NameObject("/BaseFont"): NameObject("/Helvetica"),
                    }
                )
                font_ref = writer._add_object(font)
                page[NameObject("/Resources")] = DictionaryObject(
                    {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
                )
                escaped = (
                    text.replace("\\", "\\\\")
                    .replace("(", "\\(")
                    .replace(")", "\\)")
                )
                stream = DecodedStreamObject()
                stream.set_data(
                    f"BT /F1 12 Tf 40 320 Td ({escaped}) Tj ET".encode("latin-1")
                )
                page[NameObject("/Contents")] = writer._add_object(stream)
        buf = io.BytesIO()
        writer.write(buf)
        return buf.getvalue()

    return _build
