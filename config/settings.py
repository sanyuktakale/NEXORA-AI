"""Centralized environment and path configuration for NEXORA AI.

All environment variables are read safely with sensible defaults so the app
launches cleanly even when optional keys or a local `.env` file are absent.
API keys are never hardcoded and are excluded from `repr()` and status dumps.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import os
from pathlib import Path

from dotenv import load_dotenv

from utils.helpers import (
    mask_secret,
    parse_non_negative_int,
    parse_port,
    parse_positive_int,
)

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 150
DEFAULT_RAG_TOP_K = 5
DEFAULT_SEARCH_TOP_K = 5
DEFAULT_GNANI_STT_URL = "https://api.vachana.ai/stt/v3"
DEFAULT_GNANI_MODEL = "prisma-v3.0"
DEFAULT_GNANI_LANGUAGE = "indic-auto"
DEFAULT_GNANI_TIMEOUT_SECONDS = 30
DEFAULT_AUTH_SESSION_TTL_SECONDS = 12 * 60 * 60

# Resolve the repository root from `config/settings.py` -> `NEXORA-AI/`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_path(raw_path: str | None, default_path: Path) -> Path:
    """Resolve an optional path string relative to `PROJECT_ROOT`."""
    if not raw_path or not raw_path.strip():
        return default_path
    candidate = Path(raw_path.strip()).expanduser()
    if candidate.is_absolute():
        return candidate
    return (PROJECT_ROOT / candidate).resolve()


@dataclass(frozen=True)
class Settings:
    """Immutable application settings loaded from environment variables."""

    app_name: str
    app_env: str
    app_port: int
    data_dir: Path
    assets_dir: Path
    sqlite_db_path: Path
    chroma_db_path: Path
    gemini_model: str = DEFAULT_GEMINI_MODEL
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    chunk_size: int = DEFAULT_CHUNK_SIZE
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
    rag_top_k: int = DEFAULT_RAG_TOP_K
    search_top_k: int = DEFAULT_SEARCH_TOP_K
    gnani_stt_url: str = DEFAULT_GNANI_STT_URL
    gnani_model: str = DEFAULT_GNANI_MODEL
    gnani_language: str = DEFAULT_GNANI_LANGUAGE
    gnani_timeout_seconds: int = DEFAULT_GNANI_TIMEOUT_SECONDS
    auth_session_ttl_seconds: int = DEFAULT_AUTH_SESSION_TTL_SECONDS
    # `repr=False` prevents accidental secret leakage in logs or tracebacks.
    gemini_api_key: str = field(default="", repr=False)
    gnani_api_key: str = field(default="", repr=False)
    auth_secret_key: str = field(default="", repr=False)

    @property
    def has_gemini_key(self) -> bool:
        """Return True when a non-empty Gemini API key is configured."""
        return bool(self.gemini_api_key.strip())

    @property
    def has_gnani_key(self) -> bool:
        """Return True when a non-empty Gnani API key is configured."""
        return bool(self.gnani_api_key.strip())

    @property
    def has_auth_secret(self) -> bool:
        """Return True when a persistent `AUTH_SECRET_KEY` is configured."""
        return bool(self.auth_secret_key.strip())

    def safe_summary(self) -> dict[str, str | int]:
        """Return non-sensitive configuration metadata suitable for UI display."""
        return {
            "app_name": self.app_name,
            "app_env": self.app_env,
            "app_port": self.app_port,
            "data_dir": str(self.data_dir),
            "sqlite_db_path": str(self.sqlite_db_path),
            "chroma_db_path": str(self.chroma_db_path),
            "gemini_model": self.gemini_model,
            "embedding_model": self.embedding_model,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "rag_top_k": self.rag_top_k,
            "search_top_k": self.search_top_k,
            "gnani_model": self.gnani_model,
            "gnani_language": self.gnani_language,
            "gnani_timeout_seconds": self.gnani_timeout_seconds,
            "auth_session_ttl_seconds": self.auth_session_ttl_seconds,
            "auth_secret_key": mask_secret(self.auth_secret_key),
            "gemini_api_key": mask_secret(self.gemini_api_key),
            "gnani_api_key": mask_secret(self.gnani_api_key),
        }

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> Settings:
        """Load `.env` (if present) and construct a validated `Settings` object."""
        target_env = env_file or (PROJECT_ROOT / ".env")
        if target_env.is_file():
            # `override=False` ensures shell environment variables win over `.env`.
            load_dotenv(dotenv_path=target_env, override=False)

        data_dir = PROJECT_ROOT / "data"
        assets_dir = PROJECT_ROOT / "assets"

        chunk_size = parse_positive_int(
            os.getenv("CHUNK_SIZE"),
            DEFAULT_CHUNK_SIZE,
            minimum=100,
            maximum=8000,
        )
        default_overlap = min(DEFAULT_CHUNK_OVERLAP, chunk_size - 1)
        raw_overlap = parse_non_negative_int(
            os.getenv("CHUNK_OVERLAP"),
            default_overlap,
            maximum=chunk_size - 1,
        )
        rag_top_k = parse_positive_int(
            os.getenv("RAG_TOP_K"),
            DEFAULT_RAG_TOP_K,
            minimum=1,
            maximum=12,
        )
        search_top_k = parse_positive_int(
            os.getenv("SEARCH_TOP_K"),
            DEFAULT_SEARCH_TOP_K,
            minimum=1,
            maximum=20,
        )
        gnani_timeout_seconds = parse_positive_int(
            os.getenv("GNANI_TIMEOUT_SECONDS"),
            DEFAULT_GNANI_TIMEOUT_SECONDS,
            minimum=5,
            maximum=120,
        )
        auth_session_ttl_seconds = parse_positive_int(
            os.getenv("AUTH_SESSION_TTL_SECONDS"),
            DEFAULT_AUTH_SESSION_TTL_SECONDS,
            minimum=300,
            maximum=7 * 24 * 60 * 60,
        )

        return cls(
            app_name=(os.getenv("APP_NAME") or "").strip() or "NEXORA AI",
            app_env=(os.getenv("APP_ENV") or "").strip() or "development",
            app_port=parse_port(os.getenv("APP_PORT"), default=8501),
            data_dir=data_dir,
            assets_dir=assets_dir,
            sqlite_db_path=_resolve_path(
                os.getenv("SQLITE_DB_PATH"),
                data_dir / "nexora.db",
            ),
            chroma_db_path=_resolve_path(
                os.getenv("CHROMA_DB_PATH"),
                PROJECT_ROOT / "chroma_db",
            ),
            gemini_model=(os.getenv("GEMINI_MODEL") or "").strip() or DEFAULT_GEMINI_MODEL,
            embedding_model=(os.getenv("EMBEDDING_MODEL") or "").strip()
            or DEFAULT_EMBEDDING_MODEL,
            chunk_size=chunk_size,
            chunk_overlap=raw_overlap,
            rag_top_k=rag_top_k,
            search_top_k=search_top_k,
            gnani_stt_url=(os.getenv("GNANI_STT_URL") or "").strip()
            or DEFAULT_GNANI_STT_URL,
            gnani_model=(os.getenv("GNANI_MODEL") or "").strip() or DEFAULT_GNANI_MODEL,
            gnani_language=(os.getenv("GNANI_LANGUAGE") or "").strip()
            or DEFAULT_GNANI_LANGUAGE,
            gnani_timeout_seconds=gnani_timeout_seconds,
            auth_session_ttl_seconds=auth_session_ttl_seconds,
            gemini_api_key=(os.getenv("GEMINI_API_KEY") or "").strip(),
            gnani_api_key=(os.getenv("GNANI_API_KEY") or "").strip(),
            auth_secret_key=(os.getenv("AUTH_SECRET_KEY") or "").strip(),
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached `Settings` instance for the current process."""
    return Settings.from_env()


def reset_settings_cache() -> None:
    """Clear the cached settings instance (useful in automated tests)."""
    get_settings.cache_clear()
