"""PDF text extraction and processing service for NEXORA AI (Cycle 7)."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
from typing import Final

from pypdf import PdfReader
from pypdf.errors import FileNotDecryptedError, PdfReadError

from database.sqlite_manager import (
    DatabaseError,
    DocumentPageRecord,
    DocumentRecord,
    SQLiteManager,
)
from services.document_service import (
    MAX_DOCUMENT_SIZE_BYTES,
    DocumentService,
    DocumentValidationError,
)
from utils.helpers import get_logger

LOGGER = get_logger(__name__)

MAX_PDF_PAGES: Final[int] = 200
_SUPPORTED_PDF_STATUS_SKIP: Final[frozenset[str]] = frozenset({"processed", "no_text"})
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HORIZONTAL_SPACE_RE = re.compile(r"[^\S\n]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


class PDFProcessingError(Exception):
    """Raised when a document cannot be queued or retrieved for PDF processing."""


@dataclass(frozen=True)
class PDFProcessingResult:
    """Structured outcome returned by PDFProcessingService.process_document."""

    document: DocumentRecord
    pages: list[DocumentPageRecord]
    status: str
    skipped: bool
    total_pages: int
    extracted_pages: int
    extracted_char_count: int
    message: str


def normalize_extracted_text(raw_text: str) -> str:
    """Normalize excessive whitespace while preserving meaningful paragraph breaks."""
    if not raw_text:
        return ""

    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ")
    text = _CONTROL_CHARS_RE.sub("", text)

    lines: list[str] = []
    for raw_line in text.split("\n"):
        cleaned_line = _HORIZONTAL_SPACE_RE.sub(" ", raw_line).strip()
        lines.append(cleaned_line)

    normalized = "\n".join(lines)
    normalized = _MULTI_NEWLINE_RE.sub("\n\n", normalized)
    return normalized.strip()


def _compute_file_sha256(file_path: Path) -> str:
    """Compute the SHA-256 hex digest of an uploaded file without modifying it."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


class PDFProcessingService:
    """Extracts and persists per-page PDF text from stored workspace documents."""

    def __init__(
        self,
        sqlite_manager: SQLiteManager,
        document_service: DocumentService,
        max_pages: int = MAX_PDF_PAGES,
        max_file_size_bytes: int = MAX_DOCUMENT_SIZE_BYTES,
    ) -> None:
        if max_pages <= 0:
            raise ValueError("max_pages must be a positive integer.")
        if max_file_size_bytes <= 0:
            raise ValueError("max_file_size_bytes must be a positive integer.")
        self._sqlite_manager = sqlite_manager
        self._document_service = document_service
        self._max_pages = max_pages
        self._max_file_size_bytes = max_file_size_bytes

    def get_extracted_pages(
        self, workspace_id: int, document_id: int, *, user_id: int | None = None
    ) -> list[DocumentPageRecord]:
        """Return persisted extracted pages for a stored workspace document."""
        return self._sqlite_manager.list_document_pages(
            workspace_id, document_id, user_id=user_id
        )

    def get_total_extracted_pages(
        self, workspace_id: int, *, user_id: int | None = None
    ) -> int:
        """Return the total number of extracted pages stored across the workspace."""
        return self._sqlite_manager.get_total_extracted_pages(
            workspace_id, user_id=user_id
        )

    def _record_failure(
        self,
        workspace_id: int,
        document: DocumentRecord,
        error_message: str,
        *,
        status: str = "failed",
        processed_hash: str = "",
        page_count: int = 0,
        user_id: int | None = None,
    ) -> PDFProcessingResult:
        """Persist a failed or no_text status and return a structured result."""
        updated = self._sqlite_manager.mark_document_processing_status(
            workspace_id=workspace_id,
            document_id=document.id,
            status=status,
            error_message=error_message,
            processed_hash=processed_hash,
            page_count=page_count,
            clear_pages=True,
            user_id=user_id,
        )
        final_doc = updated if updated is not None else document
        return PDFProcessingResult(
            document=final_doc,
            pages=[],
            status=status,
            skipped=False,
            total_pages=page_count,
            extracted_pages=0,
            extracted_char_count=0,
            message=error_message,
        )

    def process_document(
        self,
        workspace_id: int,
        document_id: int,
        *,
        user_id: int | None = None,
        force: bool = False,
    ) -> PDFProcessingResult:
        """Extract text page by page from an already uploaded PDF document."""
        document = self._document_service.get_document(
            workspace_id, document_id, user_id=user_id
        )
        if document is None:
            raise PDFProcessingError(
                "The selected document was not found in the active workspace."
            )

        if document.file_type.lower() != "pdf":
            raise PDFProcessingError(
                f"Only PDF documents can be processed in this cycle (received '{document.file_type.upper()}')."
            )

        try:
            file_path = self._document_service.resolve_document_path(
                document, user_id=user_id
            )
        except DocumentValidationError as exc:
            LOGGER.warning(
                "Unsafe storage reference for document %s: %s",
                document.document_uid,
                exc,
            )
            return self._record_failure(
                workspace_id,
                document,
                "Stored document path is invalid or outside the managed documents directory.",
                user_id=user_id,
            )

        if file_path.suffix.lower() != ".pdf":
            return self._record_failure(
                workspace_id,
                document,
                "Stored file does not have a valid .pdf extension and cannot be processed.",
                user_id=user_id,
            )

        if not file_path.exists() or not file_path.is_file():
            return self._record_failure(
                workspace_id,
                document,
                "The uploaded PDF file is missing from local storage and cannot be processed.",
                user_id=user_id,
            )

        try:
            actual_size = file_path.stat().st_size
        except OSError as exc:
            LOGGER.warning(
                "Failed to inspect size of document %s: %s",
                document.document_uid,
                exc,
            )
            return self._record_failure(
                workspace_id,
                document,
                "Could not read the uploaded PDF file metadata from local storage.",
                user_id=user_id,
            )

        if actual_size == 0:
            return self._record_failure(
                workspace_id,
                document,
                "The PDF file is empty (0 bytes) and contains no extractable text.",
                user_id=user_id,
            )

        if actual_size > self._max_file_size_bytes:
            max_mb = self._max_file_size_bytes // (1024 * 1024)
            return self._record_failure(
                workspace_id,
                document,
                f"PDF exceeds the maximum supported processing size of {max_mb} MB.",
                user_id=user_id,
            )

        try:
            file_hash = _compute_file_sha256(file_path)
        except OSError as exc:
            LOGGER.warning(
                "Failed to hash document %s: %s", document.document_uid, exc
            )
            return self._record_failure(
                workspace_id,
                document,
                "Unable to read the uploaded PDF file from local storage.",
                user_id=user_id,
            )

        if (
            not force
            and document.status in _SUPPORTED_PDF_STATUS_SKIP
            and document.processed_hash == file_hash
        ):
            if document.status == "processed":
                existing_pages = self._sqlite_manager.list_document_pages(
                    workspace_id, document.id, user_id=user_id
                )
                if existing_pages:
                    return PDFProcessingResult(
                        document=document,
                        pages=existing_pages,
                        status="processed",
                        skipped=True,
                        total_pages=document.page_count,
                        extracted_pages=len(existing_pages),
                        extracted_char_count=document.extracted_char_count,
                        message=(
                            "Document is unchanged since the last extraction; "
                            "skipped redundant reprocessing."
                        ),
                    )
            elif document.status == "no_text":
                return PDFProcessingResult(
                    document=document,
                    pages=[],
                    status="no_text",
                    skipped=True,
                    total_pages=document.page_count,
                    extracted_pages=0,
                    extracted_char_count=0,
                    message=(
                        document.processing_error
                        or "Document is unchanged and has no extractable text; OCR is not supported in this cycle."
                    ),
                )

        try:
            with file_path.open("rb") as handle:
                reader = PdfReader(handle, strict=False)
                if reader.is_encrypted:
                    return self._record_failure(
                        workspace_id,
                        document,
                        "This PDF is encrypted or password-protected. Please upload an unencrypted PDF.",
                        processed_hash=file_hash,
                        user_id=user_id,
                    )

                total_pages = len(reader.pages)
                if total_pages == 0:
                    return self._record_failure(
                        workspace_id,
                        document,
                        "This PDF contains 0 pages and has no extractable text.",
                        processed_hash=file_hash,
                        user_id=user_id,
                    )

                if total_pages > self._max_pages:
                    return self._record_failure(
                        workspace_id,
                        document,
                        f"This PDF has {total_pages} pages, exceeding the cycle limit of {self._max_pages} pages.",
                        processed_hash=file_hash,
                        page_count=total_pages,
                        user_id=user_id,
                    )

                extracted_pages: list[tuple[int, str]] = []
                for page_index, page in enumerate(reader.pages, start=1):
                    raw_text = page.extract_text() or ""
                    cleaned_text = normalize_extracted_text(raw_text)
                    if cleaned_text:
                        extracted_pages.append((page_index, cleaned_text))
        except FileNotDecryptedError:
            return self._record_failure(
                workspace_id,
                document,
                "This PDF is encrypted or password-protected. Please upload an unencrypted PDF.",
                processed_hash=file_hash,
                user_id=user_id,
            )
        except (PdfReadError, NotImplementedError, ValueError, TypeError, KeyError, IndexError, EOFError, OSError) as exc:
            LOGGER.warning(
                "PDF extraction failed for document %s: %s",
                document.document_uid,
                exc,
            )
            return self._record_failure(
                workspace_id,
                document,
                "The PDF appears corrupted, malformed, or uses an unsupported PDF structure.",
                processed_hash=file_hash,
                user_id=user_id,
            )
        except DatabaseError:
            raise

        if not extracted_pages:
            return self._record_failure(
                workspace_id,
                document,
                "No extractable text was found in this PDF. It may be a scanned or image-only PDF, and OCR is not supported in this cycle.",
                status="no_text",
                processed_hash=file_hash,
                page_count=total_pages,
                user_id=user_id,
            )

        updated_doc = self._sqlite_manager.save_document_extraction(
            workspace_id=workspace_id,
            document_id=document.id,
            document_uid=document.document_uid,
            processed_hash=file_hash,
            pages=extracted_pages,
            total_page_count=total_pages,
            user_id=user_id,
        )
        stored_pages = self._sqlite_manager.list_document_pages(
            workspace_id, document.id, user_id=user_id
        )
        return PDFProcessingResult(
            document=updated_doc,
            pages=stored_pages,
            status="processed",
            skipped=False,
            total_pages=total_pages,
            extracted_pages=len(stored_pages),
            extracted_char_count=updated_doc.extracted_char_count,
            message=(
                f"Extracted text from {len(stored_pages)} of {total_pages} "
                f"page(s) ({updated_doc.extracted_char_count:,} characters)."
            ),
        )
