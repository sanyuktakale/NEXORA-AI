"""ChromaDB vector store placeholder for future NEXORA AI RAG cycles."""

from __future__ import annotations

from pathlib import Path


class VectorStoreManager:
    """Placeholder interface for future local ChromaDB vector storage.

    Cycle 2 establishes the boundary for semantic indexing and retrieval
    without adding ChromaDB dependencies or creating vector collections yet.
    """

    def __init__(self, persist_directory: Path) -> None:
        self.persist_directory = persist_directory

    def describe(self) -> dict[str, str | bool]:
        """Return safe metadata about the planned ChromaDB directory."""
        return {
            "backend": "ChromaDB",
            "status": "Planned (not implemented in Cycle 2)",
            "path": str(self.persist_directory),
            "exists": self.persist_directory.exists(),
        }

    def query(self, text: str, top_k: int = 5) -> list[dict[str, str]]:
        """Query the vector store for similar chunks (planned for a future cycle)."""
        raise NotImplementedError(
            "ChromaDB vector store integration is planned for an upcoming cycle."
        )
