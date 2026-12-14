"""Business logic and AI integrations for NEXORA AI.

All modules in `services/` are pure Python and must never import `streamlit`,
keeping business logic independent and easy to unit-test.
"""

from services.ai_service import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_SYSTEM_INSTRUCTION,
    MAX_HISTORY_MESSAGES,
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
from services.chunking_service import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    ChunkingError,
    TextChunk,
    TextChunker,
    build_chunk_id,
)
from services.document_service import (
    ALLOWED_DOCUMENT_EXTENSIONS,
    MAX_DOCUMENT_SIZE_BYTES,
    DocumentService,
    DocumentValidationError,
    format_file_size,
)
from services.embedding_service import (
    DEFAULT_EMBEDDING_DIMENSION,
    DEFAULT_EMBEDDING_MODEL,
    EmbeddingError,
    EmbeddingModelError,
    EmbeddingService,
    EmbeddingValidationError,
)
from services.indexing_service import (
    IndexingError,
    IndexingResult,
    VectorIndexingService,
    compute_extracted_content_hash,
)
from services.knowledge_service import KnowledgeService
from services.notes_service import NotesService, NoteValidationError
from services.pdf_service import (
    MAX_PDF_PAGES,
    PDFProcessingError,
    PDFProcessingResult,
    PDFProcessingService,
    normalize_extracted_text,
)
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
    "ChunkingError",
    "DEFAULT_CHUNK_OVERLAP",
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_EMBEDDING_DIMENSION",
    "DEFAULT_EMBEDDING_MODEL",
    "DEFAULT_MAX_OUTPUT_TOKENS",
    "DEFAULT_SYSTEM_INSTRUCTION",
    "DocumentService",
    "DocumentValidationError",
    "EmbeddingError",
    "EmbeddingModelError",
    "EmbeddingService",
    "EmbeddingValidationError",
    "IndexingError",
    "IndexingResult",
    "KnowledgeService",
    "MAX_DOCUMENT_SIZE_BYTES",
    "MAX_HISTORY_MESSAGES",
    "MAX_PDF_PAGES",
    "NoteValidationError",
    "NotesService",
    "PDFProcessingError",
    "PDFProcessingResult",
    "PDFProcessingService",
    "SpeechService",
    "TextChunk",
    "TextChunker",
    "VectorIndexingService",
    "WorkspaceService",
    "WorkspaceStatus",
    "build_chunk_id",
    "build_system_instruction",
    "compute_extracted_content_hash",
    "format_file_size",
    "normalize_extracted_text",
    "try_answer_date_query",
]
