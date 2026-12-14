"""Business logic and future AI integration placeholders for NEXORA AI.

All modules in `services/` are pure Python and must never import `streamlit`,
keeping business logic independent and easy to unit-test.
"""

from services.ai_service import AIService
from services.knowledge_service import KnowledgeService
from services.speech_service import SpeechService
from services.workspace_service import WorkspaceService, WorkspaceStatus

__all__ = [
    "AIService",
    "KnowledgeService",
    "SpeechService",
    "WorkspaceService",
    "WorkspaceStatus",
]
