"""Pure-Python authentication and session management service (Cycle 14).

Security design:
- Passwords are never stored in plaintext. Every password is hashed using
  OpenSSL `hashlib.scrypt` (`N=16384, r=8, p=1, dklen=64`) with a unique
  16-byte random salt per user and verified in constant time via
  `hmac.compare_digest`.
- Sessions use opaque 256-bit random tokens (`secrets.token_urlsafe(32)`).
  Only the keyed `HMAC-SHA256` digest is persisted in SQLite (`user_sessions`);
  the raw token lives solely in the active caller/UI session state and is
  validated for expiry and server-side revocation on every request.
- Session signing keys come from `AUTH_SECRET_KEY` in the environment. When
  unset locally, an ephemeral process-scoped CSPRNG key is generated at runtime
  (never a hardcoded literal secret).
- Passwords, hashes, tokens, digests, and keys are excluded from logs and `repr`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import re
import secrets
import sqlite3
from typing import Final

from config.settings import DEFAULT_AUTH_SESSION_TTL_SECONDS
from database.sqlite_manager import DatabaseError, SQLiteManager, UserRecord
from utils.helpers import get_logger

LOGGER = get_logger("nexora.services.auth")

SCRYPT_N: Final[int] = 16_384
SCRYPT_R: Final[int] = 8
SCRYPT_P: Final[int] = 1
SCRYPT_DKLEN: Final[int] = 64
SCRYPT_MAXMEM: Final[int] = 32 * 1024 * 1024
SALT_BYTES: Final[int] = 16

MIN_USERNAME_LEN: Final[int] = 3
MAX_USERNAME_LEN: Final[int] = 32
MIN_PASSWORD_LEN: Final[int] = 8
MAX_PASSWORD_LEN: Final[int] = 128
MAX_DISPLAY_NAME_LEN: Final[int] = 80
MAX_EMAIL_LEN: Final[int] = 254

_USERNAME_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z0-9_.-]{3,32}$")
_EMAIL_RE: Final[re.Pattern[str]] = re.compile(r"^[^@\s<>]+@[^@\s<>]+\.[^@\s<>]+$")
_HAS_ALPHA_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z]")
_HAS_DIGIT_RE: Final[re.Pattern[str]] = re.compile(r"[0-9]")

# Lazily generated CSPRNG key used only when AUTH_SECRET_KEY is unset in env.
_PROCESS_EPHEMERAL_SECRET: bytes | None = None


def _get_process_ephemeral_secret() -> bytes:
    """Return a non-hardcoded CSPRNG key scoped to the running process."""
    global _PROCESS_EPHEMERAL_SECRET
    if _PROCESS_EPHEMERAL_SECRET is None:
        _PROCESS_EPHEMERAL_SECRET = secrets.token_bytes(32)
    return _PROCESS_EPHEMERAL_SECRET


# Fixed salt+digest used solely to equalize timing when a login username does not exist.
_DUMMY_SCRYPT_HASH: str | None = None


class AuthError(Exception):
    """Base error raised for authentication or session failures."""


class AuthValidationError(AuthError):
    """Raised when registration or login inputs violate validation rules."""


class AuthenticationError(AuthError):
    """Raised when credentials fail verification or an account is inactive."""


@dataclass(frozen=True)
class AuthenticatedSession:
    """Validated user session context attached to authenticated requests."""

    user: UserRecord
    session_id: int
    expires_at: str


@dataclass(frozen=True)
class LoginResult:
    """Structured result emitted by `AuthService.login()`."""

    user: UserRecord
    token: str = field(repr=False)
    expires_at: str


def hash_password(password: str, *, salt: bytes | None = None) -> str:
    """Derive a salted `scrypt` password hash string safe for database storage."""
    if not isinstance(password, str) or not password or "\x00" in password:
        raise AuthValidationError("Password must be a non-empty string.")
    salt_bytes = secrets.token_bytes(SALT_BYTES) if salt is None else bytes(salt)
    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt_bytes,
        n=SCRYPT_N,
        r=SCRYPT_R,
        p=SCRYPT_P,
        maxmem=SCRYPT_MAXMEM,
        dklen=SCRYPT_DKLEN,
    )
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${salt_bytes.hex()}${derived.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify `password` against a stored `scrypt` hash in constant time."""
    if not isinstance(password, str) or not isinstance(stored_hash, str):
        return False
    if "\x00" in password or not password:
        return False
    parts = stored_hash.split("$")
    if len(parts) != 6 or parts[0] != "scrypt":
        return False
    try:
        n_val = int(parts[1])
        r_val = int(parts[2])
        p_val = int(parts[3])
        salt_bytes = bytes.fromhex(parts[4])
        expected = bytes.fromhex(parts[5])
    except ValueError:
        return False
    if n_val <= 1 or r_val <= 0 or p_val <= 0 or not salt_bytes or not expected:
        return False

    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt_bytes,
        n=n_val,
        r=r_val,
        p=p_val,
        maxmem=SCRYPT_MAXMEM,
        dklen=len(expected),
    )
    return hmac.compare_digest(derived, expected)


def _dummy_verify_timing(password: str) -> None:
    """Perform constant-cost `scrypt` work when username lookup misses."""
    global _DUMMY_SCRYPT_HASH
    if _DUMMY_SCRYPT_HASH is None:
        _DUMMY_SCRYPT_HASH = hash_password("Dummy!Password123")
    verify_password(password or "invalid-password", _DUMMY_SCRYPT_HASH)


def validate_username(raw_username: str) -> str:
    """Validate and normalize a username (3–32 lowercase ASCII chars)."""
    if not isinstance(raw_username, str):
        raise AuthValidationError("Username must be a text string.")
    clean = raw_username.strip().lower()
    if not _USERNAME_RE.fullmatch(clean):
        raise AuthValidationError(
            "Username must be 3–32 characters using lowercase letters, numbers, `.`, `_`, or `-`."
        )
    return clean


def validate_email(raw_email: str) -> str:
    """Validate and normalize an email address."""
    if not isinstance(raw_email, str):
        raise AuthValidationError("Email must be a text string.")
    clean = raw_email.strip().lower()
    if not clean or len(clean) > MAX_EMAIL_LEN or not _EMAIL_RE.fullmatch(clean):
        raise AuthValidationError("Please enter a valid email address.")
    return clean


def validate_display_name(raw_display_name: str, *, fallback: str) -> str:
    """Normalize an optional display name or fall back to username."""
    if raw_display_name is None:
        return fallback
    if not isinstance(raw_display_name, str):
        raise AuthValidationError("Display name must be a text string.")
    clean = " ".join(raw_display_name.strip().split())
    if not clean:
        return fallback
    if len(clean) > MAX_DISPLAY_NAME_LEN:
        raise AuthValidationError(
            f"Display name must be {MAX_DISPLAY_NAME_LEN} characters or fewer."
        )
    return clean


def validate_password(raw_password: str) -> str:
    """Enforce baseline password length and character diversity without mutating it."""
    if not isinstance(raw_password, str) or "\x00" in raw_password or not raw_password.strip():
        raise AuthValidationError("Please enter a valid password.")
    if len(raw_password) < MIN_PASSWORD_LEN:
        raise AuthValidationError(
            f"Password must be at least {MIN_PASSWORD_LEN} characters long."
        )
    if len(raw_password) > MAX_PASSWORD_LEN:
        raise AuthValidationError(
            f"Password must be {MAX_PASSWORD_LEN} characters or fewer."
        )
    if not _HAS_ALPHA_RE.search(raw_password) or not _HAS_DIGIT_RE.search(raw_password):
        raise AuthValidationError(
            "Password must include at least one letter and one number."
        )
    return raw_password


def _parse_utc_iso(ts: str) -> datetime | None:
    """Parse stored UTC ISO-8601 timestamps safely."""
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


class AuthService:
    """Pure-Python authentication, password hashing, and session lifecycle service."""

    def __init__(
        self,
        sqlite_manager: SQLiteManager,
        *,
        session_secret: str = "",
        session_ttl_seconds: int = DEFAULT_AUTH_SESSION_TTL_SECONDS,
    ) -> None:
        if isinstance(session_ttl_seconds, bool) or not isinstance(session_ttl_seconds, int) or session_ttl_seconds <= 0:
            raise ValueError("session_ttl_seconds must be a positive integer.")
        self._sqlite_manager = sqlite_manager
        cleaned_secret = (session_secret or "").strip()
        self._has_persistent_secret = bool(cleaned_secret)
        self._secret_bytes = (
            cleaned_secret.encode("utf-8")
            if cleaned_secret
            else _get_process_ephemeral_secret()
        )
        self._session_ttl_seconds = session_ttl_seconds

    @property
    def has_persistent_secret(self) -> bool:
        """Return True when `AUTH_SECRET_KEY` was supplied via environment."""
        return self._has_persistent_secret

    @property
    def session_ttl_seconds(self) -> int:
        """Return configured session lifetime in seconds."""
        return self._session_ttl_seconds

    def _digest_token(self, raw_token: str) -> str:
        """Compute keyed HMAC-SHA256 digest so raw session tokens are never persisted."""
        return hmac.new(
            self._secret_bytes,
            raw_token.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()

    def register_user(
        self,
        username: str,
        email: str,
        password: str,
        *,
        display_name: str = "",
    ) -> UserRecord:
        """Validate inputs, hash password via `scrypt`, create user, and provision workspace."""
        clean_username = validate_username(username)
        clean_email = validate_email(email)
        clean_password = validate_password(password)
        clean_display = validate_display_name(display_name, fallback=clean_username)
        pw_hash = hash_password(clean_password)

        try:
            user = self._sqlite_manager.create_user(
                username=clean_username,
                email=clean_email,
                display_name=clean_display,
                password_hash=pw_hash,
            )
        except DatabaseError as exc:
            cause = exc.__cause__
            if isinstance(cause, sqlite3.IntegrityError) or "unique" in str(exc).lower():
                raise AuthValidationError(
                    "An account with that username or email already exists."
                ) from exc
            raise

        self._sqlite_manager.ensure_user_workspace(
            user.id,
            name=f"{user.display_name}'s Workspace",
        )
        LOGGER.info("Registered new NEXORA user (user_id=%d, username=%s).", user.id, user.username)
        return user

    def login(
        self,
        identifier: str,
        password: str,
        *,
        ttl_seconds: int | None = None,
    ) -> LoginResult:
        """Authenticate credentials and issue an HMAC-backed server session."""
        if not isinstance(identifier, str) or not identifier.strip():
            raise AuthValidationError("Please enter your username or email.")
        if not isinstance(password, str) or not password or "\x00" in password:
            raise AuthValidationError("Please enter your password.")

        user = self._sqlite_manager.get_user_by_identifier(identifier)
        if user is None or not user.is_active:
            _dummy_verify_timing(password)
            LOGGER.warning("Authentication failed (unknown or inactive user).")
            raise AuthenticationError("Invalid username/email or password.")

        if not verify_password(password, user.password_hash):
            LOGGER.warning("Authentication failed (user_id=%d).", user.id)
            raise AuthenticationError("Invalid username/email or password.")

        effective_ttl = self._session_ttl_seconds if ttl_seconds is None else ttl_seconds
        if isinstance(effective_ttl, bool) or not isinstance(effective_ttl, int) or effective_ttl <= 0:
            raise AuthValidationError("Session lifetime must be a positive integer.")

        raw_token = secrets.token_urlsafe(32)
        digest = self._digest_token(raw_token)
        expires_at = (
            datetime.now(timezone.utc) + timedelta(seconds=effective_ttl)
        ).strftime("%Y-%m-%dT%H:%M:%SZ")

        self._sqlite_manager.create_user_session(user.id, digest, expires_at)
        self._sqlite_manager.update_user_last_login(user.id)
        refreshed = self._sqlite_manager.get_user_by_id(user.id) or user

        LOGGER.info("User signed in (user_id=%d, username=%s).", refreshed.id, refreshed.username)
        return LoginResult(user=refreshed, token=raw_token, expires_at=expires_at)

    def validate_session(
        self,
        raw_token: str | None,
        *,
        now: datetime | None = None,
    ) -> AuthenticatedSession | None:
        """Validate session token against SQLite digest, revocation flag, and expiry."""
        if not isinstance(raw_token, str):
            return None
        clean_token = raw_token.strip()
        if not clean_token or len(clean_token) > 512:
            return None

        digest = self._digest_token(clean_token)
        loaded = self._sqlite_manager.get_session_with_user(digest)
        if loaded is None:
            return None

        session, user = loaded
        if session.revoked or not user.is_active:
            return None

        expires_dt = _parse_utc_iso(session.expires_at)
        current_dt = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
        if expires_dt is None or expires_dt <= current_dt:
            self._sqlite_manager.revoke_session_by_digest(digest)
            LOGGER.info("Expired session revoked (session_id=%d, user_id=%d).", session.id, user.id)
            return None

        self._sqlite_manager.touch_session(session.id)
        return AuthenticatedSession(
            user=user,
            session_id=session.id,
            expires_at=session.expires_at,
        )

    def logout(self, raw_token: str | None) -> bool:
        """Revoke the active session token server-side."""
        if not isinstance(raw_token, str) or not raw_token.strip():
            return False
        digest = self._digest_token(raw_token.strip())
        revoked = self._sqlite_manager.revoke_session_by_digest(digest)
        if revoked:
            LOGGER.info("User session revoked on logout.")
        return revoked

    def revoke_all_sessions(self, user_id: int) -> int:
        """Invalidate all active sessions for `user_id`."""
        return self._sqlite_manager.revoke_all_user_sessions(user_id)
