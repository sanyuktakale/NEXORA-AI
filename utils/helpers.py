"""General-purpose helper functions shared across NEXORA AI layers.

This module uses only the Python standard library so any package (`config`,
`database`, `services`, or `components`) can import it without circular
dependencies.
"""

from __future__ import annotations

from datetime import datetime
import hashlib
import logging
from pathlib import Path
from zoneinfo import ZoneInfo

APP_TIMEZONE_NAME = "Asia/Kolkata"


def ensure_directory(path: Path) -> Path:
    """Create a directory (and missing parents) if it does not already exist."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def parse_port(raw_value: str | None, default: int = 8501) -> int:
    """Safely parse a TCP port string, falling back to `default` when invalid."""
    if not raw_value:
        return default
    try:
        port = int(raw_value.strip())
    except ValueError:
        return default
    if 1 <= port <= 65535:
        return port
    return default


def parse_positive_int(
    raw_value: str | None,
    default: int,
    *,
    minimum: int = 1,
    maximum: int | None = None,
) -> int:
    """Safely parse a bounded positive integer string, falling back to `default`."""
    if not raw_value:
        return default
    try:
        parsed = int(raw_value.strip())
    except ValueError:
        return default
    if parsed < minimum:
        return default
    if maximum is not None and parsed > maximum:
        return default
    return parsed


def parse_non_negative_int(
    raw_value: str | None,
    default: int,
    *,
    maximum: int | None = None,
) -> int:
    """Safely parse a bounded non-negative integer string, falling back to `default`."""
    return parse_positive_int(
        raw_value,
        default,
        minimum=0,
        maximum=maximum,
    )


def compute_text_sha256(text: str) -> str:
    """Compute a deterministic SHA-256 hex digest for UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_bool(raw_value: str | None, default: bool = False) -> bool:
    """Safely parse a boolean environment variable string."""
    if not raw_value:
        return default
    normalized = raw_value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    return default


def mask_secret(value: str | None) -> str:
    """Return a non-sensitive status label without exposing secret characters."""
    if value and value.strip():
        return "Configured"
    return "Not configured"


def get_current_datetime(timezone_name: str = APP_TIMEZONE_NAME) -> datetime:
    """Return the current timezone-aware datetime dynamically."""
    return datetime.now(ZoneInfo(timezone_name))


def resolve_app_datetime(
    now: datetime | None = None,
    timezone_name: str = APP_TIMEZONE_NAME,
) -> datetime:
    """Normalize an optional datetime to `timezone_name` (or fetch current time)."""
    tz = ZoneInfo(timezone_name)
    if now is None:
        return get_current_datetime(timezone_name)
    if now.tzinfo is None:
        return now.replace(tzinfo=tz)
    return now.astimezone(tz)


def get_current_date_context(
    now: datetime | None = None,
    timezone_name: str = APP_TIMEZONE_NAME,
) -> str:
    """Format current date, weekday, time, and timezone for AI context."""
    current_datetime = resolve_app_datetime(now=now, timezone_name=timezone_name)
    return (
        f"Current date: {current_datetime.strftime('%d %B %Y')}\n"
        f"Current day: {current_datetime.strftime('%A')}\n"
        f"Current time: {current_datetime.strftime('%I:%M %p')}\n"
        f"Timezone: {timezone_name} (India Standard Time)"
    )


def get_logger(name: str = "nexora", level: int = logging.INFO) -> logging.Logger:
    """Return a console logger configured once per logger name."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger
