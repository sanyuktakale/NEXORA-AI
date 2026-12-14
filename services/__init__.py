"""Business logic and future AI integration placeholders for NEXORA AI.

All modules in `services/` are pure Python and must never import `streamlit`,
keeping business logic independent and easy to unit-test.
"""

from services.ai_service import AIService
from services.document_service import (
    ALLOWED_DOCUMENT_EXTENSIONS,
    MAX_DOCUMENT_SIZE_BYTES,
    DocumentService,
    DocumentValidationError,
    format_file_size,
)
from services.knowledge_service import KnowledgeService
from services.notes_service import NotesService, NoteValidationError
from services.speech_service import SpeechService
from services.workspace_service import WorkspaceService, WorkspaceStatus

__all__ = [
    "ALLOWED_DOCUMENT_EXTENSIONS",
    "AIService",
    "DocumentService",
    "DocumentValidationError",
    "KnowledgeService",
    "MAX_DOCUMENT_SIZE_BYTES",
    "NoteValidationError",
    "NotesService",
    "SpeechService",
    "WorkspaceService",
    "WorkspaceStatus",
    "format_file_size",
]
