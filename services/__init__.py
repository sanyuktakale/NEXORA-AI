"""Business logic and AI integrations for NEXORA AI.

All modules in `services/` are pure Python and must never import `streamlit`,
keeping business logic independent and easy to unit-test.
"""

from services.ai_service import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_SYSTEM_INSTRUCTION,
    AIConfigurationError,
    AIProviderError,
    AIService,
    AIServiceError,
    AIValidationError,
    ChatMessage,
    ChatResponse,
    build_system_instruction,
    try_answer_date_query,
)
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
    "AIConfigurationError",
    "AIProviderError",
    "AIService",
    "AIServiceError",
    "AIValidationError",
    "ALLOWED_DOCUMENT_EXTENSIONS",
    "ChatMessage",
    "ChatResponse",
    "DEFAULT_MAX_OUTPUT_TOKENS",
    "DEFAULT_SYSTEM_INSTRUCTION",
    "DocumentService",
    "DocumentValidationError",
    "KnowledgeService",
    "MAX_DOCUMENT_SIZE_BYTES",
    "NoteValidationError",
    "NotesService",
    "SpeechService",
    "WorkspaceService",
    "WorkspaceStatus",
    "build_system_instruction",
    "format_file_size",
    "try_answer_date_query",
]
