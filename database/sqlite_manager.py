"""SQLite metadata storage placeholder for future NEXORA AI cycles."""

from __future__ import annotations

from pathlib import Path


class SQLiteManager:
    """Placeholder interface for future local SQLite persistence.

    Cycle 2 defines the module boundary and path configuration without
    creating database schemas or opening connections prematurely.
    """

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    def describe(self) -> dict[str, str | bool]:
        """Return safe, non-destructive metadata about the planned SQLite store."""
        return {
            "backend": "SQLite",
            "status": "Planned (not implemented in Cycle 2)",
            "path": str(self.db_path),
            "exists": self.db_path.exists(),
        }

    def connect(self) -> None:
        """Open a SQLite connection (planned for a future cycle)."""
        raise NotImplementedError(
            "SQLite database integration is planned for an upcoming cycle."
        )
