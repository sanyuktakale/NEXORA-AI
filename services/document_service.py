"""Pure-Python document upload, validation, storage, and metadata service."""

from __future__ import annotations

from pathlib import Path, PurePosixPath
import re
import uuid

from database.sqlite_manager import DocumentRecord, SQLiteManager
from database.vector_store import VectorStoreError, VectorStoreManager
from utils.helpers import ensure_directory, get_logger

LOGGER = get_logger("nexora.services.documents")

ALLOWED_DOCUMENT_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".txt"})
MAX_DOCUMENT_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_SAFE_STEM_LENGTH = 100

_UNSAFE_CHARS_PATTERN = re.compile(r"[^A-Za-z0-9._-]+")
_MULTI_UNDERSCORE_PATTERN = re.compile(r"_+")


class DocumentValidationError(ValueError):
    """Raised when an uploaded filename, extension, size, or path is invalid."""


def format_file_size(size_bytes: int) -> str:
    """Format a byte count into a beginner-friendly human-readable string."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.2f} MB"


class DocumentService:
    """Manages safe local document storage and SQLite metadata persistence.

    Cycle 5 handles upload, validation, storage, listing, and deletion only.
    PDF parsing, chunking, embeddings, and RAG remain scheduled for later cycles.
    """

    def __init__(
        self,
        sqlite_manager: SQLiteManager,
        storage_root: Path,
        max_file_size_bytes: int = MAX_DOCUMENT_SIZE_BYTES,
        vector_store: VectorStoreManager | None = None,
    ) -> None:
        self.sqlite_manager = sqlite_manager
        self.storage_root = storage_root
        self.max_file_size_bytes = max_file_size_bytes
        self.vector_store = vector_store

    def validate_filename(self, raw_filename: str) -> tuple[str, str]:
        """Validate and sanitize an uploaded filename without allowing traversal.

        Returns `(safe_filename, file_type)` where `file_type` is `pdf` or `txt`.
        """
        if not isinstance(raw_filename, str):
            raise DocumentValidationError("Filename must be a string.")
        if "\x00" in raw_filename:
            raise DocumentValidationError("Unsafe filename: null bytes are not allowed.")

        stripped = raw_filename.strip()
        if not stripped:
            raise DocumentValidationError("Filename cannot be empty.")

        if "/" in stripped or "\\" in stripped or ":" in stripped:
            raise DocumentValidationError(
                "Unsafe filename: path separators and drive prefixes are not allowed."
            )
        if stripped in {".", ".."} or ".." in stripped:
            raise DocumentValidationError(
                "Unsafe filename: relative path traversal is not allowed."
            )
        if stripped.startswith("."):
            raise DocumentValidationError(
                "Hidden or dot-prefixed filenames are not allowed."
            )

        parsed = PurePosixPath(stripped)
        suffix = parsed.suffix.lower()
        if suffix not in ALLOWED_DOCUMENT_EXTENSIONS:
            allowed_list = ", ".join(sorted(ALLOWED_DOCUMENT_EXTENSIONS))
            raise DocumentValidationError(
                f"Unsupported file type '{suffix or 'unknown'}'. "
                f"Only {allowed_list} files are supported."
            )

        raw_stem = parsed.stem
        sanitized_stem = _UNSAFE_CHARS_PATTERN.sub("_", raw_stem)
        sanitized_stem = _MULTI_UNDERSCORE_PATTERN.sub("_", sanitized_stem).strip("._")
        if not sanitized_stem:
            raise DocumentValidationError(
                "Filename must contain at least one alphanumeric character."
            )

        sanitized_stem = sanitized_stem[:MAX_SAFE_STEM_LENGTH]
        safe_filename = f"{sanitized_stem}{suffix}"
        file_type = suffix.lstrip(".")
        return safe_filename, file_type

    def validate_file_bytes(self, content: bytes) -> int:
        """Validate uploaded payload size without executing or parsing file contents."""
        if not isinstance(content, (bytes, bytearray)):
            raise DocumentValidationError("Uploaded file content must be bytes.")
        size_bytes = len(content)
        if size_bytes <= 0:
            raise DocumentValidationError("Uploaded file cannot be empty (0 bytes).")
        if size_bytes > self.max_file_size_bytes:
            max_label = format_file_size(self.max_file_size_bytes)
            raise DocumentValidationError(
                f"File exceeds the maximum allowed size of {max_label}."
            )
        return size_bytes

    def upload_document(
        self,
        workspace_id: int,
        raw_filename: str,
        content: bytes,
        *,
        user_id: int | None = None,
    ) -> DocumentRecord:
        """Validate, store uniquely on disk, and record document metadata in SQLite."""
        if workspace_id <= 0:
            raise DocumentValidationError("A valid workspace ID is required.")
        if user_id is not None:
            ws = self.sqlite_manager.get_workspace_by_id(workspace_id, user_id=user_id)
            if ws is None:
                raise DocumentValidationError("Workspace access denied or workspace not found.")

        safe_filename, file_type = self.validate_filename(raw_filename)
        size_bytes = self.validate_file_bytes(content)

        document_uid = f"doc_{uuid.uuid4().hex[:16]}"
        storage_base = ensure_directory(self.storage_root).resolve()
        workspace_dir = ensure_directory(storage_base / f"ws_{workspace_id}").resolve()
        stored_name = f"{document_uid}_{safe_filename}"
        target_path = (workspace_dir / stored_name).resolve()

        if not target_path.is_relative_to(storage_base):
            raise DocumentValidationError(
                "Resolved storage path escapes the allowed documents directory."
            )

        # Write raw bytes only; never execute or interpret uploaded files.
        target_path.write_bytes(bytes(content))
        relative_ref = str(target_path.relative_to(storage_base))

        try:
            return self.sqlite_manager.create_document(
                workspace_id=workspace_id,
                document_uid=document_uid,
                filename=safe_filename,
                file_type=file_type,
                file_path=relative_ref,
                file_size_bytes=size_bytes,
                status="uploaded",
                user_id=user_id,
            )
        except Exception:
            target_path.unlink(missing_ok=True)
            raise

    def list_documents(
        self, workspace_id: int, *, user_id: int | None = None
    ) -> list[DocumentRecord]:
        """List all documents registered for `workspace_id` and `user_id`."""
        if workspace_id <= 0:
            raise DocumentValidationError("A valid workspace ID is required.")
        return self.sqlite_manager.list_documents(workspace_id, user_id=user_id)

    def get_document(
        self, workspace_id: int, document_id: int, *, user_id: int | None = None
    ) -> DocumentRecord | None:
        """Fetch metadata for one document in `workspace_id` enforcing ownership."""
        if workspace_id <= 0 or document_id <= 0:
            return None
        return self.sqlite_manager.get_document_by_id(
            workspace_id, document_id, user_id=user_id
        )

    def resolve_document_path(
        self,
        document: DocumentRecord,
        *,
        user_id: int | None = None,
    ) -> Path:
        """Resolve a stored document's disk path and verify ownership + containment."""
        if user_id is not None and document.user_id != user_id:
            raise DocumentValidationError(
                "Document access denied: this file does not belong to the active user."
            )
        storage_base = self.storage_root.resolve()
        candidate = (storage_base / document.file_path).resolve()
        if not candidate.is_relative_to(storage_base):
            raise DocumentValidationError(
                "Unsafe storage reference escapes the workspace documents directory."
            )
        return candidate

    def delete_document(
        self, workspace_id: int, document_id: int, *, user_id: int | None = None
    ) -> bool:
        """Delete a document's SQLite metadata and local stored file safely."""
        if workspace_id <= 0 or document_id <= 0:
            raise DocumentValidationError("A valid workspace and document ID are required.")

        document = self.sqlite_manager.get_document_by_id(
            workspace_id, document_id, user_id=user_id
        )
        if document is None:
            return False

        target_path = self.resolve_document_path(document, user_id=user_id)
        if self.vector_store is not None:
            try:
                self.vector_store.delete_document_vectors(
                    workspace_id, document.document_uid, user_id=user_id
                )
            except VectorStoreError as exc:
                LOGGER.warning(
                    "Failed to delete ChromaDB vectors for document '%s': %s",
                    document.document_uid,
                    exc,
                )
        deleted = self.sqlite_manager.delete_document(
            workspace_id, document_id, user_id=user_id
        )
        if deleted:
            try:
                target_path.unlink(missing_ok=True)
            except OSError as exc:
                LOGGER.warning(
                    "Metadata for document '%s' removed, but failed to delete '%s': %s",
                    document.document_uid,
                    target_path,
                    exc,
                )
        return deleted
