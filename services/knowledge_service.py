"""RAG and document knowledge service placeholder for future cycles."""

from __future__ import annotations

from pathlib import Path

from database.vector_store import VectorStoreManager


class KnowledgeService:
    """Placeholder for future document ingestion and RAG retrieval workflows."""

    def __init__(self, vector_store: VectorStoreManager) -> None:
        self.vector_store = vector_store

    def ingest_document(self, file_path: Path) -> None:
        """Ingest and index a local document (planned for a future cycle)."""
        raise NotImplementedError(
            "Document ingestion and RAG indexing are planned for an upcoming cycle."
        )

    def search_knowledge(self, query: str, top_k: int = 5) -> list[dict[str, str]]:
        """Retrieve relevant knowledge chunks (planned for a future cycle)."""
        raise NotImplementedError(
            "Semantic RAG retrieval is planned for an upcoming cycle."
        )
