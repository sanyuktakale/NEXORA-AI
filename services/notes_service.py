"""Pure-Python personal notes CRUD service backed by SQLite."""

from __future__ import annotations

from database.sqlite_manager import NoteRecord, SQLiteManager

MAX_NOTE_TITLE_LENGTH = 200
MAX_NOTE_CONTENT_LENGTH = 100_000
MAX_NOTE_TAGS_LENGTH = 200


class NoteValidationError(ValueError):
    """Raised when note input fails validation or the target note is missing."""


def _normalize_tags(raw_tags: str) -> str:
    """Normalize comma-separated tags into a clean, compact string."""
    parts = [part.strip() for part in raw_tags.split(",") if part.strip()]
    return ", ".join(parts)


class NotesService:
    """Manages personal notes validation and SQLite CRUD operations."""

    def __init__(self, sqlite_manager: SQLiteManager) -> None:
        self.sqlite_manager = sqlite_manager

    def _validate_workspace_id(self, workspace_id: int) -> None:
        if workspace_id <= 0:
            raise NoteValidationError("A valid workspace ID is required.")

    def _validate_note_fields(
        self, title: str, content: str, tags: str
    ) -> tuple[str, str, str]:
        clean_title = title.strip()
        if not clean_title:
            raise NoteValidationError("Note title cannot be empty.")
        if len(clean_title) > MAX_NOTE_TITLE_LENGTH:
            raise NoteValidationError(
                f"Note title must be {MAX_NOTE_TITLE_LENGTH} characters or fewer."
            )

        clean_content = content.strip()
        if len(clean_content) > MAX_NOTE_CONTENT_LENGTH:
            raise NoteValidationError(
                f"Note content must be {MAX_NOTE_CONTENT_LENGTH} characters or fewer."
            )

        clean_tags = _normalize_tags(tags)
        if len(clean_tags) > MAX_NOTE_TAGS_LENGTH:
            raise NoteValidationError(
                f"Tags must be {MAX_NOTE_TAGS_LENGTH} characters or fewer."
            )

        return clean_title, clean_content, clean_tags

    def create_note(
        self,
        workspace_id: int,
        title: str,
        content: str = "",
        tags: str = "",
        *,
        user_id: int | None = None,
    ) -> NoteRecord:
        """Validate and persist a new note in the workspace."""
        self._validate_workspace_id(workspace_id)
        clean_title, clean_content, clean_tags = self._validate_note_fields(
            title, content, tags
        )
        return self.sqlite_manager.create_note(
            workspace_id=workspace_id,
            title=clean_title,
            content=clean_content,
            tags=clean_tags,
            user_id=user_id,
        )

    def list_notes(
        self, workspace_id: int, *, user_id: int | None = None
    ) -> list[NoteRecord]:
        """List all persisted notes for a workspace."""
        self._validate_workspace_id(workspace_id)
        return self.sqlite_manager.list_notes(workspace_id, user_id=user_id)

    def get_note(
        self, workspace_id: int, note_id: int, *, user_id: int | None = None
    ) -> NoteRecord | None:
        """Retrieve a single note by ID within `workspace_id` and optional `user_id`."""
        self._validate_workspace_id(workspace_id)
        if note_id <= 0:
            return None
        return self.sqlite_manager.get_note_by_id(
            workspace_id, note_id, user_id=user_id
        )

    def update_note(
        self,
        workspace_id: int,
        note_id: int,
        title: str,
        content: str = "",
        tags: str = "",
        *,
        user_id: int | None = None,
    ) -> NoteRecord:
        """Validate and update an existing note."""
        self._validate_workspace_id(workspace_id)
        if note_id <= 0:
            raise NoteValidationError("A valid note ID is required.")

        clean_title, clean_content, clean_tags = self._validate_note_fields(
            title, content, tags
        )
        updated = self.sqlite_manager.update_note(
            workspace_id=workspace_id,
            note_id=note_id,
            title=clean_title,
            content=clean_content,
            tags=clean_tags,
            user_id=user_id,
        )
        if updated is None:
            raise NoteValidationError(f"Note #{note_id} was not found.")
        return updated

    def delete_note(
        self, workspace_id: int, note_id: int, *, user_id: int | None = None
    ) -> bool:
        """Delete a note from the workspace. Return True if deleted."""
        self._validate_workspace_id(workspace_id)
        if note_id <= 0:
            raise NoteValidationError("A valid note ID is required.")
        return self.sqlite_manager.delete_note(workspace_id, note_id, user_id=user_id)
