"""Database and vector-storage layer for NEXORA AI."""

from database.sqlite_manager import (
    DEFAULT_WORKSPACE_KEY,
    DEFAULT_WORKSPACE_NAME,
    DatabaseError,
    DocumentPageRecord,
    DocumentRecord,
    NoteRecord,
    SQLiteManager,
    WorkspaceRecord,
)
from database.vector_store import VectorStoreManager

__all__ = [
    "DEFAULT_WORKSPACE_KEY",
    "DEFAULT_WORKSPACE_NAME",
    "DatabaseError",
    "DocumentPageRecord",
    "DocumentRecord",
    "NoteRecord",
    "SQLiteManager",
    "VectorStoreManager",
    "WorkspaceRecord",
]
