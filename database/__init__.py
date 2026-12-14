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
from database.vector_store import (
    DEFAULT_COLLECTION_NAME,
    RetrievedChunk,
    StoredVectorRecord,
    VectorStoreError,
    VectorStoreManager,
)

__all__ = [
    "DEFAULT_COLLECTION_NAME",
    "DEFAULT_WORKSPACE_KEY",
    "DEFAULT_WORKSPACE_NAME",
    "DatabaseError",
    "DocumentPageRecord",
    "DocumentRecord",
    "NoteRecord",
    "RetrievedChunk",
    "SQLiteManager",
    "StoredVectorRecord",
    "VectorStoreError",
    "VectorStoreManager",
    "WorkspaceRecord",
]
