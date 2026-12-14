"""Page-aware overlapping text chunking service for NEXORA AI (Cycle 8)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from database.sqlite_manager import DocumentPageRecord, DocumentRecord
from utils.helpers import get_logger

LOGGER = get_logger("nexora.services.chunking")

DEFAULT_CHUNK_SIZE: Final[int] = 800
DEFAULT_CHUNK_OVERLAP: Final[int] = 150

_BOUNDARY_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ")


class ChunkingError(ValueError):
    """Raised when chunking configuration or input text is invalid."""


@dataclass(frozen=True)
class TextChunk:
    """Single overlapping chunk tied deterministically to a document and page."""

    chunk_id: str
    document_id: int
    document_uid: str
    workspace_id: int
    page_number: int
    chunk_index: int
    text: str
    char_count: int
    filename: str = ""
    source_hash: str = ""


def build_chunk_id(document_uid: str, page_number: int, chunk_index: int) -> str:
    """Build a deterministic identifier so re-upserting avoids duplicate vectors."""
    clean_uid = document_uid.strip()
    if not clean_uid:
        raise ChunkingError("Document UID is required to build a stable chunk ID.")
    if page_number <= 0:
        raise ChunkingError("Page number must be a 1-based positive integer.")
    if chunk_index <= 0:
        raise ChunkingError("Chunk index must be a 1-based positive integer.")
    return f"{clean_uid}_p{page_number}_c{chunk_index}"


class TextChunker:
    """Splits extracted text and SQLite document pages into overlapping chunks."""

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> None:
        if not isinstance(chunk_size, int) or chunk_size <= 0:
            raise ChunkingError("chunk_size must be a positive integer.")
        if not isinstance(chunk_overlap, int) or chunk_overlap < 0:
            raise ChunkingError("chunk_overlap must be a non-negative integer.")
        if chunk_overlap >= chunk_size:
            raise ChunkingError("chunk_overlap must be strictly smaller than chunk_size.")
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap

    @property
    def chunk_size(self) -> int:
        """Maximum character length targeted for each chunk."""
        return self._chunk_size

    @property
    def chunk_overlap(self) -> int:
        """Target character overlap carried from one chunk into the next."""
        return self._chunk_overlap

    def _find_split_end(self, text: str, start: int, hard_end: int) -> int:
        """Prefer natural paragraph, sentence, or word boundaries before `hard_end`."""
        min_end = start + max(1, self._chunk_size // 2)
        for separator in _BOUNDARY_SEPARATORS:
            idx = text.rfind(separator, min_end, hard_end)
            if idx != -1:
                candidate = idx + len(separator) if separator != " " else idx
                if candidate > start:
                    return candidate
        return hard_end

    def _align_overlap_start(self, text: str, prev_start: int, chunk_end: int) -> int:
        """Step backward by `chunk_overlap`, snapping forward to a word start if safe."""
        raw_next = max(prev_start + 1, chunk_end - self._chunk_overlap)
        if self._chunk_overlap == 0 or raw_next >= chunk_end:
            return raw_next
        if raw_next > 0 and not text[raw_next - 1].isspace() and not text[raw_next].isspace():
            next_space = text.find(" ", raw_next, chunk_end)
            if next_space != -1:
                snapped = next_space + 1
                if snapped > prev_start and snapped < chunk_end:
                    return snapped
        return raw_next

    def chunk_text(self, text: str) -> list[str]:
        """Split a non-empty text block into cleaned overlapping chunks."""
        if not isinstance(text, str):
            raise ChunkingError("Input text must be a string.")
        cleaned = text.replace("\r\n", "\n").replace("\r", "\n").strip()
        if not cleaned:
            raise ChunkingError("Cannot split empty or whitespace-only text into chunks.")

        if len(cleaned) <= self._chunk_size:
            return [cleaned]

        chunks: list[str] = []
        total_len = len(cleaned)
        start = 0

        while start < total_len:
            while start < total_len and cleaned[start].isspace():
                start += 1
            if start >= total_len:
                break

            hard_end = min(start + self._chunk_size, total_len)
            end = hard_end if hard_end == total_len else self._find_split_end(cleaned, start, hard_end)
            piece = cleaned[start:end].strip()
            if piece:
                chunks.append(piece)

            if end >= total_len:
                break

            next_start = self._align_overlap_start(cleaned, start, end)
            if next_start <= start:
                next_start = end
            start = next_start

        if not chunks:
            raise ChunkingError("No valid text chunks could be created from input text.")
        return chunks

    def chunk_document_pages(
        self,
        document: DocumentRecord,
        pages: Sequence[DocumentPageRecord],
        *,
        source_hash: str | None = None,
    ) -> list[TextChunk]:
        """Chunk extracted SQLite document pages while preserving page attribution."""
        if document.id <= 0 or document.workspace_id <= 0:
            raise ChunkingError("Valid document and workspace IDs are required.")
        if not document.document_uid.strip():
            raise ChunkingError("Document UID is required for chunking.")
        if not pages:
            raise ChunkingError(
                "No extracted pages are available for chunking. Process the PDF first."
            )

        effective_hash = (
            source_hash.strip()
            if isinstance(source_hash, str) and source_hash.strip()
            else document.processed_hash
        )
        ordered_pages = sorted(pages, key=lambda page: page.page_number)
        result: list[TextChunk] = []

        for page in ordered_pages:
            if page.page_number <= 0:
                raise ChunkingError(
                    f"Invalid page number '{page.page_number}'; expected 1-based page indices."
                )
            if not page.text_content or not page.text_content.strip():
                continue

            page_chunks = self.chunk_text(page.text_content)
            for chunk_index, chunk_body in enumerate(page_chunks, start=1):
                chunk_id = build_chunk_id(
                    document.document_uid,
                    page.page_number,
                    chunk_index,
                )
                result.append(
                    TextChunk(
                        chunk_id=chunk_id,
                        document_id=document.id,
                        document_uid=document.document_uid,
                        workspace_id=document.workspace_id,
                        page_number=page.page_number,
                        chunk_index=chunk_index,
                        text=chunk_body,
                        char_count=len(chunk_body),
                        filename=document.filename,
                        source_hash=effective_hash,
                    )
                )

        if not result:
            raise ChunkingError(
                "Extracted pages contain no non-empty text suitable for chunking."
            )

        LOGGER.info(
            "Chunked document %s into %d chunk(s) (chunk_size=%d, chunk_overlap=%d).",
            document.document_uid,
            len(result),
            self._chunk_size,
            self._chunk_overlap,
        )
        return result
