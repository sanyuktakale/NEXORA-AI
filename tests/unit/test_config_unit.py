"""Modular pytest unit tests for Cycle 1–2 & 14 configuration and helpers."""

from __future__ import annotations

from pathlib import Path
import pytest

from config.settings import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_RAG_TOP_K,
    DEFAULT_SEARCH_TOP_K,
    Settings,
    get_settings,
    reset_settings_cache,
)
from utils.helpers import (
    APP_TIMEZONE_NAME,
    get_current_datetime,
    mask_secret,
    parse_bool,
    parse_non_negative_int,
    parse_port,
    parse_positive_int,
)

pytestmark = pytest.mark.unit


def test_settings_from_temp_env_and_secret_masking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reset_settings_cache()
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "APP_NAME=NEXORA Test",
                "APP_ENV=pytest",
                "APP_PORT=8599",
                "GEMINI_API_KEY=fake-gemini-key-abc",
                "GNANI_API_KEY=fake-gnani-key-xyz",
                "AUTH_SECRET_KEY=fake-auth-secret-000",
                "CHUNK_SIZE=600",
                "CHUNK_OVERLAP=100",
                "RAG_TOP_K=7",
                "SEARCH_TOP_K=8",
                "GNANI_TIMEOUT_SECONDS=45",
                "AUTH_SESSION_TTL_SECONDS=7200",
            ]
        ),
        encoding="utf-8",
    )
    for k in (
        "APP_NAME",
        "APP_ENV",
        "APP_PORT",
        "GEMINI_API_KEY",
        "GNANI_API_KEY",
        "AUTH_SECRET_KEY",
        "CHUNK_SIZE",
        "CHUNK_OVERLAP",
        "RAG_TOP_K",
        "SEARCH_TOP_K",
        "GNANI_TIMEOUT_SECONDS",
        "AUTH_SESSION_TTL_SECONDS",
    ):
        monkeypatch.delenv(k, raising=False)

    settings = Settings.from_env(env_file=env_file)
    assert settings.app_name == "NEXORA Test"
    assert settings.app_env == "pytest"
    assert settings.app_port == 8599
    assert settings.chunk_size == 600
    assert settings.chunk_overlap == 100
    assert settings.rag_top_k == 7
    assert settings.search_top_k == 8
    assert settings.gnani_timeout_seconds == 45
    assert settings.auth_session_ttl_seconds == 7200
    assert settings.has_gemini_key is True
    assert settings.has_gnani_key is True
    assert settings.has_auth_secret is True

    # Secrets must never appear in repr or safe_summary
    rendered_repr = repr(settings)
    summary = settings.safe_summary()
    for secret in ("fake-gemini-key-abc", "fake-gnani-key-xyz", "fake-auth-secret-000"):
        assert secret not in rendered_repr
        assert secret not in str(summary)
    assert summary["gemini_api_key"] == "Configured"
    assert summary["gnani_api_key"] == "Configured"
    assert summary["auth_secret_key"] == "Configured"


def test_invalid_numeric_env_values_fall_back_to_safe_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "APP_PORT=not-a-number",
                "CHUNK_SIZE=10",  # below min 100
                "CHUNK_OVERLAP=9999",  # above chunk_size - 1
                "RAG_TOP_K=99",  # above max 12
                "SEARCH_TOP_K=-5",
            ]
        ),
        encoding="utf-8",
    )
    for k in ("APP_PORT", "CHUNK_SIZE", "CHUNK_OVERLAP", "RAG_TOP_K", "SEARCH_TOP_K"):
        monkeypatch.delenv(k, raising=False)

    settings = Settings.from_env(env_file=env_file)
    assert settings.app_port == 8501
    assert settings.chunk_size == DEFAULT_CHUNK_SIZE
    assert settings.chunk_overlap == DEFAULT_CHUNK_OVERLAP
    assert settings.rag_top_k == DEFAULT_RAG_TOP_K
    assert settings.search_top_k == DEFAULT_SEARCH_TOP_K


def test_env_vars_override_dotenv_and_cache_resets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("APP_PORT=8511\n", encoding="utf-8")
    monkeypatch.setenv("APP_PORT", "8522")
    settings = Settings.from_env(env_file=env_file)
    assert settings.app_port == 8522

    reset_settings_cache()
    s1 = get_settings()
    s2 = get_settings()
    assert s1 is s2
    reset_settings_cache()


def test_helper_parsers_and_timezone() -> None:
    assert parse_port("0", default=8501) == 8501
    assert parse_port("65536", default=8501) == 8501
    assert parse_positive_int("15", 5, minimum=1, maximum=20) == 15
    assert parse_positive_int("25", 5, minimum=1, maximum=20) == 5
    assert parse_non_negative_int("0", 10, maximum=100) == 0
    assert parse_bool("yes") is True
    assert parse_bool("off", default=True) is False
    assert mask_secret("secret-value") == "Configured"
    assert mask_secret("   ") == "Not configured"

    dt = get_current_datetime()
    assert dt.tzinfo is not None
    assert str(dt.tzinfo) == APP_TIMEZONE_NAME
