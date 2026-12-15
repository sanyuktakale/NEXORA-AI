"""Automated tests for Cycle 8 text chunking, embeddings, ChromaDB, and UI integration."""

from __future__ import annotations

import io
import logging
import math
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from streamlit.testing.v1 import AppTest

from components.navigation import NAV_STATE_KEY
from components.pages.auth import AUTH_SESSION_TOKEN_KEY
from config.settings import PROJECT_ROOT, Settings, reset_settings_cache
from database.sqlite_manager import SQLiteManager
from database.vector_store import VectorStoreError, VectorStoreManager
from services.auth_service import AuthService
from services.chunking_service import (
    ChunkingError,
    TextChunker,
    build_chunk_id,
)
from services.document_service import DocumentService
from services.embedding_service import (
    DEFAULT_EMBEDDING_DIMENSION,
    DEFAULT_EMBEDDING_MODEL,
    EmbeddingModelError,
    EmbeddingService,
    EmbeddingValidationError,
)
from services.indexing_service import (
    IndexingError,
    VectorIndexingService,
)
from services.pdf_service import PDFProcessingService
from services.workspace_service import WorkspaceService


class _DeterministicFakeModel:
    """Fast deterministic 384D SentenceTransformer stand-in for unit and UI tests."""

    def __init__(self, dimension: int = DEFAULT_EMBEDDING_DIMENSION) -> None:
        self._dimension = dimension
        self.calls: list[list[str]] = []

    def get_sentence_embedding_dimension(self) -> int:
        return self._dimension

    def encode(
        self,
        texts: list[str],
        *,
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> list[list[float]]:
        self.calls.append(list(texts))
        vectors: list[list[float]] = []
        for text in texts:
            raw = [0.0] * self._dimension
            for idx, ch in enumerate(text.encode("utf-8")):
                raw[(idx + ch) % self._dimension] += (ch % 31) + 1.0
            if normalize_embeddings:
                norm = math.sqrt(sum(v * v for v in raw)) or 1.0
                raw = [v / norm for v in raw]
            vectors.append(raw)
        return vectors


def _build_pdf_bytes(pages: list[str]) -> bytes:
    writer = PdfWriter()
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_ref = writer._add_object(font)
    for page_text in pages:
        page = writer.add_blank_page(width=612, height=792)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
        )
        safe = page_text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 72 720 Td ({safe}) Tj ET".encode("latin-1"))
        page[NameObject("/Contents")] = writer._add_object(stream)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


class TestTextChunker(unittest.TestCase):
    """Verify overlapping chunk generation, configuration checks, and page metadata."""

    def test_chunk_overlap_bounds_and_word_preservation(self) -> None:
        with self.assertRaises(ChunkingError):
            TextChunker(chunk_size=0, chunk_overlap=0)
        with self.assertRaises(ChunkingError):
            TextChunker(chunk_size=200, chunk_overlap=-1)
        with self.assertRaises(ChunkingError):
            TextChunker(chunk_size=200, chunk_overlap=200)

        paragraph = " ".join(f"token{i:03d}" for i in range(90))
        chunker = TextChunker(chunk_size=140, chunk_overlap=35)
        chunks = chunker.chunk_text(paragraph)

        self.assertGreaterEqual(len(chunks), 4)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 140)
            self.assertTrue(chunk.strip())

        # Adjacent chunks must share overlapping trailing/leading words.
        for first, second in zip(chunks, chunks[1:]):
            first_tokens = first.split()
            second_tokens = second.split()
            self.assertTrue(
                set(first_tokens[-5:]) & set(second_tokens[:5]),
                f"Expected overlap between {first!r} and {second!r}",
            )

    def test_rejects_empty_and_invalid_text(self) -> None:
        chunker = TextChunker(chunk_size=100, chunk_overlap=20)
        for bad_input in ("", "   \n\t  ", None, 123):
            with self.assertRaises(ChunkingError):
                chunker.chunk_text(bad_input)  # type: ignore[arg-type]

    def test_stable_chunk_ids_and_page_attribution(self) -> None:
        self.assertEqual(build_chunk_id("doc_abc", 2, 3), "doc_abc_p2_c3")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db = SQLiteManager(tmp_path / "nexora.db")
            db.initialize_database()
            ws = db.ensure_default_workspace()
            doc_service = DocumentService(db, tmp_path / "docs")
            pdf_service = PDFProcessingService(db, doc_service)

            p1 = "Alpha sentence one. " * 12
            p2 = "Beta sentence two. " * 12
            doc = doc_service.upload_document(ws.id, "guide.pdf", _build_pdf_bytes([p1, p2]))
            pdf_result = pdf_service.process_document(ws.id, doc.id)

            chunker = TextChunker(chunk_size=120, chunk_overlap=25)
            chunks = chunker.chunk_document_pages(pdf_result.document, pdf_result.pages)

            page1_chunks = [c for c in chunks if c.page_number == 1]
            page2_chunks = [c for c in chunks if c.page_number == 2]
            self.assertGreater(len(page1_chunks), 1)
            self.assertGreater(len(page2_chunks), 1)
            self.assertEqual(page1_chunks[0].chunk_id, f"{doc.document_uid}_p1_c1")
            self.assertEqual(page2_chunks[0].chunk_id, f"{doc.document_uid}_p2_c1")
            for chunk in chunks:
                self.assertEqual(chunk.document_id, doc.id)
                self.assertEqual(chunk.document_uid, doc.document_uid)
                self.assertEqual(chunk.workspace_id, ws.id)


class TestEmbeddingService(unittest.TestCase):
    """Verify embedding dimensions, normalization, validation, and model error handling."""

    def test_validates_empty_and_invalid_inputs(self) -> None:
        service = EmbeddingService(model=_DeterministicFakeModel())
        with self.assertRaises(EmbeddingValidationError):
            service.embed_texts([])
        with self.assertRaises(EmbeddingValidationError):
            service.embed_texts(["valid", "   "])
        with self.assertRaises(EmbeddingValidationError):
            service.embed_text("")
        with self.assertRaises(EmbeddingValidationError):
            service.embed_texts(["valid", 42])  # type: ignore[list-item]

    def test_output_dimensions_and_finite_unit_vectors(self) -> None:
        service = EmbeddingService(model=_DeterministicFakeModel(dimension=384))
        vectors = service.embed_texts(["Python SQLite notes", "Vector storage in ChromaDB"])
        self.assertEqual(service.get_embedding_dimension(), 384)
        self.assertEqual(len(vectors), 2)
        for vec in vectors:
            self.assertEqual(len(vec), 384)
            self.assertTrue(all(isinstance(x, float) and math.isfinite(x) for x in vec))
            norm = math.sqrt(sum(x * x for x in vec))
            self.assertAlmostEqual(norm, 1.0, places=5)

    def test_missing_offline_model_raises_clear_error(self) -> None:
        service = EmbeddingService(
            model_name="nexora/nonexistent-missing-embedding-model",
            local_files_only=True,
        )
        with self.assertRaises(EmbeddingModelError):
            service.embed_text("hello world")

    def test_real_all_minilm_l6_v2_model_produces_384d_embeddings(self) -> None:
        service = EmbeddingService(
            model_name=DEFAULT_EMBEDDING_MODEL,
            local_files_only=True,
        )
        try:
            vectors = service.embed_texts(
                [
                    "Python sqlite3 stores structured workspace tables locally.",
                    "ChromaDB persists dense vector embeddings on disk.",
                    "Fresh mango smoothie recipe with cardamom.",
                ]
            )
        except EmbeddingModelError as exc:
            self.skipTest(f"Local HF cache unavailable for {DEFAULT_EMBEDDING_MODEL}: {exc}")

        self.assertEqual(len(vectors), 3)
        self.assertEqual(service.get_embedding_dimension(), 384)
        for vec in vectors:
            self.assertEqual(len(vec), 384)
            self.assertTrue(all(math.isfinite(x) for x in vec))
            self.assertAlmostEqual(math.sqrt(sum(x * x for x in vec)), 1.0, places=4)


class TestChromaVectorStoreAndIndexing(unittest.TestCase):
    """Verify ChromaDB storage, metadata, duplicate safety, deletion, restart persistence, and re-indexing."""

    def _create_stack(self, tmp_path: Path, *, chunk_size: int = 120, chunk_overlap: int = 25):
        db = SQLiteManager(tmp_path / "data" / "nexora.db")
        db.initialize_database()
        ws = db.ensure_default_workspace()
        vector_store = VectorStoreManager(tmp_path / "chroma_db")
        doc_service = DocumentService(db, tmp_path / "data" / "documents", vector_store=vector_store)
        pdf_service = PDFProcessingService(db, doc_service)
        chunker = TextChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        embedding_service = EmbeddingService(model=_DeterministicFakeModel())
        indexing_service = VectorIndexingService(db, vector_store, chunker, embedding_service)
        return db, ws, vector_store, doc_service, pdf_service, indexing_service

    def test_add_list_metadata_duplicate_safety_and_restart_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db, ws, vector_store, doc_service, pdf_service, indexing_service = self._create_stack(tmp_path)

            doc = doc_service.upload_document(
                ws.id,
                "architecture.pdf",
                _build_pdf_bytes(
                    [
                        "Page one discusses modular services cleanly. " * 6,
                        "Page two discusses SQLite and ChromaDB storage. " * 6,
                    ]
                ),
            )
            pdf_service.process_document(ws.id, doc.id)

            res1 = indexing_service.index_document(ws.id, doc.id)
            self.assertEqual(res1.status, "indexed")
            self.assertFalse(res1.skipped)
            self.assertGreaterEqual(res1.chunk_count, 4)
            self.assertEqual(res1.embedding_dimension, 384)
            self.assertEqual(res1.document.vector_status, "indexed")
            self.assertEqual(res1.document.vector_chunk_count, res1.chunk_count)

            # Repeating without changes skips embedding generation cleanly.
            res_skip = indexing_service.index_document(ws.id, doc.id)
            self.assertTrue(res_skip.skipped)
            self.assertEqual(res_skip.chunk_count, res1.chunk_count)

            # Forced upsert with identical stable IDs must not create duplicate records.
            res_force = indexing_service.index_document(ws.id, doc.id, force=True)
            self.assertFalse(res_force.skipped)
            self.assertEqual(res_force.chunk_count, res1.chunk_count)
            self.assertEqual(vector_store.count_document_vectors(ws.id, doc.document_uid), res1.chunk_count)

            # Simulate full app restart with fresh SQLiteManager and VectorStoreManager instances.
            restarted_db = SQLiteManager(tmp_path / "data" / "nexora.db")
            restarted_db.initialize_database()
            restarted_vs = VectorStoreManager(tmp_path / "chroma_db")
            persisted_doc = restarted_db.get_document_by_id(ws.id, doc.id)
            assert persisted_doc is not None
            self.assertEqual(persisted_doc.vector_status, "indexed")
            self.assertEqual(persisted_doc.vector_chunk_count, res1.chunk_count)

            stored = restarted_vs.list_document_vectors(ws.id, doc.document_uid, include_embeddings=True)
            self.assertEqual(len(stored), res1.chunk_count)
            self.assertEqual(stored[0].document_id, doc.id)
            self.assertEqual(stored[0].document_uid, doc.document_uid)
            self.assertEqual(stored[0].workspace_id, ws.id)
            self.assertEqual(stored[0].page_number, 1)
            self.assertEqual(stored[0].chunk_id, f"{doc.document_uid}_p1_c1")
            self.assertEqual(stored[0].filename, "architecture.pdf")
            self.assertEqual(stored[0].embedding_dimension, 384)
            self.assertIsNotNone(stored[0].embedding)
            self.assertEqual(len(stored[0].embedding or []), 384)
            self.assertTrue(any(item.page_number == 2 for item in stored))

    def test_reindexing_changed_content_replaces_stale_vectors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db, ws, vector_store, doc_service, pdf_service, indexing_service = self._create_stack(tmp_path)

            doc = doc_service.upload_document(
                ws.id,
                "evolving.pdf",
                _build_pdf_bytes(["Original multi-chunk content sentence. " * 10]),
            )
            pdf_service.process_document(ws.id, doc.id)
            first = indexing_service.index_document(ws.id, doc.id)
            self.assertGreater(first.chunk_count, 1)

            # Simulate extracted PDF content changing in SQLite.
            updated_doc = db.save_document_extraction(
                workspace_id=ws.id,
                document_id=doc.id,
                document_uid=doc.document_uid,
                processed_hash="new_content_hash_v2",
                pages=[(1, "Short updated summary.")],
                total_page_count=1,
            )
            self.assertEqual(updated_doc.vector_status, "stale")

            # Indexing again must detect the change without force=True and drop old chunks.
            reindexed = indexing_service.index_document(ws.id, doc.id)
            self.assertFalse(reindexed.skipped)
            self.assertEqual(reindexed.chunk_count, 1)
            stored = vector_store.list_document_vectors(ws.id, doc.document_uid)
            self.assertEqual(len(stored), 1)
            self.assertEqual(stored[0].text, "Short updated summary.")
            self.assertEqual(stored[0].chunk_id, f"{doc.document_uid}_p1_c1")

    def test_vector_deletion_isolation_and_document_delete_sync(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db, ws, vector_store, doc_service, pdf_service, indexing_service = self._create_stack(tmp_path)

            d1 = doc_service.upload_document(ws.id, "one.pdf", _build_pdf_bytes(["Document one text."]))
            d2 = doc_service.upload_document(ws.id, "two.pdf", _build_pdf_bytes(["Document two text."]))
            pdf_service.process_document(ws.id, d1.id)
            pdf_service.process_document(ws.id, d2.id)
            indexing_service.index_document(ws.id, d1.id)
            indexing_service.index_document(ws.id, d2.id)
            self.assertEqual(vector_store.count_workspace_vectors(ws.id), 2)

            removed = indexing_service.delete_document_vectors(ws.id, d1.id)
            self.assertEqual(removed, 1)
            self.assertEqual(vector_store.count_document_vectors(ws.id, d1.document_uid), 0)
            self.assertEqual(vector_store.count_document_vectors(ws.id, d2.document_uid), 1)

            reloaded_d1 = db.get_document_by_id(ws.id, d1.id)
            assert reloaded_d1 is not None
            self.assertEqual(reloaded_d1.vector_status, "not_indexed")
            self.assertEqual(reloaded_d1.vector_chunk_count, 0)

            # Deleting document #2 must also remove its ChromaDB vectors cleanly.
            doc_service.delete_document(ws.id, d2.id)
            self.assertEqual(vector_store.count_workspace_vectors(ws.id), 0)

    def test_handles_storage_errors_ineligible_docs_and_never_logs_document_text(self) -> None:
        secret_phrase = "CONFIDENTIAL_SALARY_998877"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db = SQLiteManager(tmp_path / "data" / "nexora.db")
            db.initialize_database()
            ws = db.ensure_default_workspace()

            # Point ChromaDB directory to an existing file to trigger VectorStoreError safely.
            bad_chroma_path = tmp_path / "not_a_directory"
            bad_chroma_path.write_text("blocker", encoding="utf-8")
            bad_store = VectorStoreManager(bad_chroma_path)
            doc_service = DocumentService(db, tmp_path / "data" / "documents")
            pdf_service = PDFProcessingService(db, doc_service)
            chunker = TextChunker(chunk_size=120, chunk_overlap=20)
            embedding_service = EmbeddingService(model=_DeterministicFakeModel())
            indexing_service = VectorIndexingService(db, bad_store, chunker, embedding_service)

            unprocessed = doc_service.upload_document(ws.id, "raw.pdf", _build_pdf_bytes([secret_phrase]))
            with self.assertRaises(IndexingError):
                indexing_service.index_document(ws.id, unprocessed.id)

            pdf_service.process_document(ws.id, unprocessed.id)
            with self.assertLogs("nexora", level=logging.INFO) as captured:
                failed = indexing_service.index_document(ws.id, unprocessed.id)

            self.assertEqual(failed.status, "failed")
            self.assertEqual(failed.document.vector_status, "failed")
            self.assertTrue(failed.document.indexing_error)
            joined_logs = "\n".join(captured.output)
            self.assertNotIn(secret_phrase, joined_logs)

    def test_legacy_cycle7_database_migrates_and_gitignore_excludes_chroma(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy_cycle7.db"
            import sqlite3

            with sqlite3.connect(db_path) as conn:
                conn.execute(
                    """
                    CREATE TABLE workspaces (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        workspace_key TEXT NOT NULL UNIQUE,
                        name TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE documents (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        document_uid TEXT NOT NULL UNIQUE,
                        workspace_id INTEGER NOT NULL,
                        filename TEXT NOT NULL,
                        file_type TEXT NOT NULL,
                        file_path TEXT NOT NULL,
                        file_size_bytes INTEGER NOT NULL DEFAULT 0,
                        status TEXT NOT NULL DEFAULT 'uploaded',
                        processed_hash TEXT NOT NULL DEFAULT '',
                        page_count INTEGER NOT NULL DEFAULT 0,
                        extracted_char_count INTEGER NOT NULL DEFAULT 0,
                        processing_error TEXT NOT NULL DEFAULT '',
                        processed_at TEXT NOT NULL DEFAULT '',
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
            manager = SQLiteManager(db_path)
            manager.initialize_database()
            with manager.get_connection() as conn:
                cols = {
                    str(row["name"])
                    for row in conn.execute("PRAGMA table_info(documents)").fetchall()
                }
            for col in (
                "vector_status",
                "vector_chunk_count",
                "indexed_hash",
                "embedding_model",
                "indexing_error",
                "indexed_at",
            ):
                self.assertIn(col, cols)

        for ignored_path in ("chroma_db/", "chroma_db/chroma.sqlite3", ".chroma/", "vector_store/"):
            res = subprocess.run(
                ["git", "check-ignore", "-q", ignored_path],
                cwd=PROJECT_ROOT,
                check=False,
            )
            self.assertEqual(res.returncode, 0, f"Expected {ignored_path} to be gitignored.")

    def test_documents_page_apptest_indexes_and_clears_vectors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            env = {
                "APP_ENV": "test",
                "APP_PORT": "8501",
                "SQLITE_DB_PATH": str(tmp_path / "data" / "nexora.db"),
                "CHROMA_DB_PATH": str(tmp_path / "chroma_db"),
            }
            with patch.dict(os.environ, env, clear=False):
                reset_settings_cache()
                settings = Settings(
                    app_name="NEXORA AI",
                    app_env="test",
                    app_port=8501,
                    data_dir=tmp_path / "data",
                    assets_dir=tmp_path / "assets",
                    sqlite_db_path=tmp_path / "data" / "nexora.db",
                    chroma_db_path=tmp_path / "chroma_db",
                    gemini_model="gemini-2.5-flash",
                    embedding_model=DEFAULT_EMBEDDING_MODEL,
                    chunk_size=120,
                    chunk_overlap=25,
                )
                ws_service = WorkspaceService(settings)
                ws_service.initialize_storage()
                auth_service = AuthService(ws_service.sqlite_manager)
                user = auth_service.register_user("vecuser", "vec@example.com", "VecPass123!")
                ws = ws_service.ensure_user_workspace(user.id, display_name=user.display_name)
                token = auth_service.login("vecuser", "VecPass123!").token
                doc_service = DocumentService(
                    ws_service.sqlite_manager,
                    settings.data_dir / "documents",
                    vector_store=ws_service.vector_store,
                )
                pdf_service = PDFProcessingService(ws_service.sqlite_manager, doc_service)
                doc = doc_service.upload_document(
                    ws.id,
                    "study.pdf",
                    _build_pdf_bytes(["Embeddings convert text chunks into vectors cleanly."]),
                    user_id=user.id,
                )
                pdf_service.process_document(ws.id, doc.id, user_id=user.id)

                fake_model = _DeterministicFakeModel()
                with patch("config.settings.get_settings", return_value=settings), patch.object(
                    EmbeddingService, "_load_model", return_value=fake_model
                ):
                    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
                    app.session_state[AUTH_SESSION_TOKEN_KEY] = token
                    app = app.run(timeout=10)
                    self.assertFalse(app.exception)
                    app.sidebar.radio[0].set_value("My Documents").run(timeout=10)
                    self.assertFalse(app.exception)
                    self.assertEqual(app.session_state[NAV_STATE_KEY], "My Documents")

                    index_btn = next(b for b in app.button if b.key == f"index_vectors_{doc.id}")
                    index_btn.click().run(timeout=10)
                    self.assertFalse(app.exception)

                    updated = ws_service.sqlite_manager.get_document_by_id(ws.id, doc.id, user_id=user.id)
                    assert updated is not None
                    self.assertEqual(updated.vector_status, "indexed")
                    self.assertGreaterEqual(updated.vector_chunk_count, 1)

                    del_btn = next(b for b in app.button if b.key == f"delete_vectors_{doc.id}")
                    del_btn.click().run(timeout=10)
                    self.assertFalse(app.exception)

                    cleared = ws_service.sqlite_manager.get_document_by_id(ws.id, doc.id, user_id=user.id)
                    assert cleared is not None
                    self.assertEqual(cleared.vector_status, "not_indexed")
                    self.assertEqual(cleared.vector_chunk_count, 0)
                reset_settings_cache()


if __name__ == "__main__":
    unittest.main()
