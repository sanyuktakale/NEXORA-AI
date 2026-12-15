"""Automated tests for Cycle 10 semantic search, verified RAG citations, and UI integration."""

from __future__ import annotations

import ast
import io
import os
from pathlib import Path
import tempfile
from time import perf_counter
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from streamlit.testing.v1 import AppTest

from components.navigation import NAV_STATE_KEY
from components.pages.auth import AUTH_SESSION_TOKEN_KEY
from config.settings import PROJECT_ROOT, Settings, reset_settings_cache
from database.sqlite_manager import SQLiteManager
from services.auth_service import AuthService
from database.vector_store import VectorStoreManager
from services.ai_service import AIService
from services.chunking_service import TextChunker
from services.document_service import DocumentService
from services.embedding_service import DEFAULT_EMBEDDING_MODEL, EmbeddingService
from services.indexing_service import VectorIndexingService
from services.pdf_service import PDFProcessingService
from services.rag_service import RAGService
from services.semantic_search_service import (
    DEFAULT_MIN_SIMILARITY,
    MAX_SEARCH_QUERY_CHARS,
    RELEVANCE_SCORE_EXPLANATION,
    SearchStorageError,
    SearchValidationError,
    SemanticSearchService,
)
from services.workspace_service import WorkspaceService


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
    for text in pages:
        page = writer.add_blank_page(width=612, height=792)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
        )
        safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 72 720 Td ({safe}) Tj ET".encode("latin-1"))
        page[NameObject("/Contents")] = writer._add_object(stream)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


class TestSemanticSearchAndCitations(unittest.TestCase):
    """Verify standalone semantic search, filtering, citations, performance, and UI."""

    _cached_model: object | None = None

    @classmethod
    def _get_real_model(cls):
        if cls._cached_model is not None:
            return cls._cached_model
        probe = EmbeddingService(model_name=DEFAULT_EMBEDDING_MODEL, local_files_only=True)
        probe.embed_text("warmup check")
        cls._cached_model = probe._model
        return cls._cached_model

    def _create_workspace_stack(
        self,
        tmp_path: Path,
        *,
        gemini_key: str = "",
        chunk_size: int = 240,
        chunk_overlap: int = 40,
    ):
        real_model = self._get_real_model()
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
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            search_top_k=5,
            gemini_api_key=gemini_key,
        )
        ws_svc = WorkspaceService(settings)
        ws = ws_svc.initialize_workspace()
        db = ws_svc.sqlite_manager
        vs = ws_svc.vector_store
        doc_svc = DocumentService(db, settings.data_dir / "documents", vector_store=vs)
        pdf_svc = PDFProcessingService(db, doc_svc)
        chunker = TextChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        emb_svc = EmbeddingService(model_name=DEFAULT_EMBEDDING_MODEL, model=real_model)
        idx_svc = VectorIndexingService(db, vs, chunker, emb_svc)
        search_svc = SemanticSearchService(db, vs, emb_svc, default_top_k=5)
        return settings, ws, db, vs, doc_svc, pdf_svc, emb_svc, idx_svc, search_svc

    def _add_indexed_pdf(
        self,
        ws_id: int,
        doc_svc: DocumentService,
        pdf_svc: PDFProcessingService,
        idx_svc: VectorIndexingService,
        filename: str,
        pages: list[str],
    ):
        doc = doc_svc.upload_document(ws_id, filename, _build_pdf_bytes(pages))
        pdf_svc.process_document(ws_id, doc.id)
        idx_svc.index_document(ws_id, doc.id)
        return doc_svc.get_document(ws_id, doc.id)

    def test_exact_synonym_paraphrase_multidoc_and_no_result_search(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, ws, _, vs, doc_svc, pdf_svc, _, idx_svc, search_svc = (
                self._create_workspace_stack(Path(tmp))
            )
            arch_doc = self._add_indexed_pdf(
                ws.id,
                doc_svc,
                pdf_svc,
                idx_svc,
                "architecture_notes.pdf",
                [
                    "NEXORA AI stores structured tables inside SQLite at data/nexora.db on local disk.",
                    "ChromaDB persists 384-dimensional normalized vector embeddings in chroma_db/.",
                ],
            )
            budget_doc = self._add_indexed_pdf(
                ws.id,
                doc_svc,
                pdf_svc,
                idx_svc,
                "travel_policy.pdf",
                [
                    "Quarterly corporate travel expenditure must not exceed 4000 USD per department.",
                ],
            )
            assert arch_doc is not None and budget_doc is not None

            # 1. Exact terms across multiple documents
            exact_res = search_svc.search(ws.id, "SQLite data/nexora.db structured tables", top_k=3)
            self.assertGreaterEqual(exact_res.returned_count, 1)
            self.assertEqual(exact_res.matches[0].rank, 1)
            self.assertEqual(exact_res.matches[0].document_name, "architecture_notes.pdf")
            self.assertEqual(exact_res.matches[0].page_number, 1)
            self.assertEqual(exact_res.matches[0].document_uid, arch_doc.document_uid)
            self.assertEqual(exact_res.matches[0].document_id, arch_doc.id)
            self.assertEqual(
                exact_res.matches[0].chunk_id,
                f"{arch_doc.document_uid}_p1_c1",
            )
            self.assertEqual(exact_res.relevance_guide, RELEVANCE_SCORE_EXPLANATION)

            # Results are strictly ranked descending by cosine relevance score.
            for first, second in zip(exact_res.matches, exact_res.matches[1:]):
                self.assertGreaterEqual(first.relevance_score, second.relevance_score)

            # 2. Synonyms / paraphrased query (no exact "SQLite" or "4000 USD" keywords)
            synonym_budget = search_svc.search(
                ws.id,
                "Maximum airfare and hotel spending limit per quarter",
                top_k=3,
            )
            self.assertGreaterEqual(synonym_budget.returned_count, 1)
            self.assertEqual(synonym_budget.matches[0].document_name, "travel_policy.pdf")
            self.assertEqual(synonym_budget.matches[0].page_number, 1)

            synonym_db = search_svc.search(
                ws.id,
                "Where are relational database records saved locally?",
                top_k=3,
            )
            self.assertGreaterEqual(synonym_db.returned_count, 1)
            self.assertEqual(synonym_db.matches[0].document_name, "architecture_notes.pdf")
            self.assertEqual(synonym_db.matches[0].page_number, 1)

            # Every returned match must reference an actual stored ChromaDB chunk.
            for match in exact_res.matches + synonym_budget.matches:
                stored = vs.list_document_vectors(ws.id, match.document_uid)
                self.assertTrue(
                    any(
                        s.chunk_id == match.chunk_id
                        and s.page_number == match.page_number
                        and s.filename == match.document_name
                        for s in stored
                    )
                )

            # 3. Unrelated / no-result query under default similarity threshold
            no_match = search_svc.search(
                ws.id,
                "How to ferment sourdough croissant pastry dough overnight",
                top_k=3,
                min_similarity=DEFAULT_MIN_SIMILARITY,
            )
            self.assertEqual(no_match.returned_count, 0)
            self.assertEqual(no_match.matches, [])
            self.assertIn("similarity threshold", no_match.status_message.lower())

    def test_workspace_and_document_filters_isolate_excerpts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, ws1, db, _, doc_svc, pdf_svc, emb_svc, idx_svc, search_svc = (
                self._create_workspace_stack(Path(tmp))
            )
            ws2 = db.create_workspace("Second Workspace", "workspace-two")

            d_arch = self._add_indexed_pdf(
                ws1.id,
                doc_svc,
                pdf_svc,
                idx_svc,
                "arch_only.pdf",
                ["SQLite stores local workspace metadata."],
            )
            d_fin = self._add_indexed_pdf(
                ws1.id,
                doc_svc,
                pdf_svc,
                idx_svc,
                "finance_only.pdf",
                ["SECRET_PAYROLL_TOKEN: Quarterly executive bonus budget is 90000 USD."],
            )
            d_ws2 = self._add_indexed_pdf(
                ws2.id,
                doc_svc,
                pdf_svc,
                idx_svc,
                "ws2_doc.pdf",
                ["SQLite and quarterly bonus budget inside workspace two."],
            )
            assert d_arch is not None and d_fin is not None and d_ws2 is not None

            # Scoping to arch_only.pdf must never expose finance_only.pdf content.
            scoped = search_svc.search(
                ws1.id,
                "Quarterly executive bonus budget",
                document_id=d_arch.id,
                top_k=5,
                min_similarity=-1.0,
            )
            self.assertEqual(scoped.scope_type, "document")
            for match in scoped.matches:
                self.assertEqual(match.document_uid, d_arch.document_uid)
                self.assertNotIn("SECRET_PAYROLL_TOKEN", match.excerpt)
                self.assertNotIn("SECRET_PAYROLL_TOKEN", match.full_chunk_text)

            # Workspace 1 search must never leak Workspace 2 documents.
            ws1_res = search_svc.search(ws1.id, "SQLite workspace", top_k=10, min_similarity=-1.0)
            self.assertFalse(any(m.document_uid == d_ws2.document_uid for m in ws1_res.matches))

            # Invalid / cross-workspace document filter raises SearchValidationError.
            with self.assertRaises(SearchValidationError):
                search_svc.search(ws1.id, "SQLite", document_id=d_ws2.id)

            # Empty / invalid queries raise SearchValidationError cleanly.
            for bad in ("", "   \n  ", None, "x" * (MAX_SEARCH_QUERY_CHARS + 1)):
                with self.assertRaises(SearchValidationError):
                    search_svc.search(ws1.id, bad)  # type: ignore[arg-type]

            # Works standalone even without Gemini API key; storage errors wrap into SearchStorageError.
            with patch.object(emb_svc, "embed_text", side_effect=SearchStorageError("mock error")):
                with self.assertRaises(SearchStorageError):
                    search_svc.search(ws1.id, "SQLite")

    def test_rag_citations_verify_retrieved_chunks_and_flag_hallucinations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings, ws, db, vs, doc_svc, pdf_svc, emb_svc, idx_svc, search_svc = (
                self._create_workspace_stack(Path(tmp), gemini_key="fake-key-cycle10")
            )
            doc = self._add_indexed_pdf(
                ws.id,
                doc_svc,
                pdf_svc,
                idx_svc,
                "architecture_spec.pdf",
                [
                    "Page one explains SQLite storage.",
                    "Page two specifies ChromaDB HNSW cosine collections.",
                ],
            )
            assert doc is not None

            # Confirm semantic_search_service stays independent of RAG / AI generation.
            source_tree = ast.parse(
                (PROJECT_ROOT / "services" / "semantic_search_service.py").read_text(
                    encoding="utf-8"
                )
            )
            imported = {
                alias.name
                for node in ast.walk(source_tree)
                if isinstance(node, ast.ImportFrom) and node.module
                for alias in [SimpleNamespace(name=node.module)]
            }
            self.assertNotIn("services.rag_service", imported)
            self.assertNotIn("services.ai_service", imported)

            # Simulate Gemini returning one valid [Source 1] and one hallucinated [Source 9].
            class _MixedCitationModels:
                def generate_content(self, *, model, contents, config):
                    return SimpleNamespace(
                        text=(
                            "ChromaDB HNSW cosine collections are used [Source 1]. "
                            "Unrelated external guess [Source 9]."
                        )
                    )

                def list(self):
                    return []

            ai_svc = AIService(settings, client=SimpleNamespace(models=_MixedCitationModels()))
            rag_svc = RAGService(db, vs, emb_svc, ai_svc, default_top_k=1)

            result = rag_svc.ask_question(ws.id, "What does ChromaDB store?", top_k=1)
            self.assertEqual(len(result.sources), 1)
            self.assertEqual(result.cited_source_numbers, [1])
            self.assertEqual(result.invalid_citations, [9])
            self.assertIn("[Source 9]", result.citation_warning)
            self.assertNotIn("[Source 9]", result.answer)
            self.assertTrue(result.sources[0].cited_in_answer)
            self.assertTrue(result.sources[0].verified_chunk)
            self.assertEqual(result.sources[0].filename, "architecture_spec.pdf")
            self.assertEqual(result.sources[0].page_number, 2)

            # Confirm citation matches actual stored ChromaDB chunk.
            stored = vs.list_document_vectors(ws.id, doc.document_uid)
            self.assertTrue(
                any(
                    s.chunk_id == result.sources[0].chunk_id
                    and s.page_number == result.sources[0].page_number
                    for s in stored
                )
            )

            # Standalone semantic search also succeeds on the same collection with zero LLM calls.
            search_res = search_svc.search(ws.id, "ChromaDB HNSW cosine", top_k=1)
            self.assertEqual(search_res.returned_count, 1)
            self.assertEqual(search_res.matches[0].chunk_id, result.sources[0].chunk_id)

    def test_search_performance_on_multi_document_collection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, ws, _, vs, doc_svc, pdf_svc, _, idx_svc, search_svc = (
                self._create_workspace_stack(Path(tmp), chunk_size=180, chunk_overlap=30)
            )
            topics = [
                ("databases.pdf", "SQLite transactional persistence uses WAL journaling for reliability. "),
                ("vectors.pdf", "ChromaDB stores dense 384-dimensional embeddings for similarity lookup. "),
                ("security.pdf", "Environment secrets load safely via dotenv without committing credentials. "),
                ("parsing.pdf", "PyPDF extracts clean page-numbered text streams from uploaded PDF files. "),
                ("interface.pdf", "Streamlit renders interactive workspace tabs for documents, notes, and search. "),
            ]
            for idx, (fname, sentence) in enumerate(topics, start=1):
                pages = [f"Section {p} of doc {idx}: " + (sentence * 4) for p in range(1, 4)]
                self._add_indexed_pdf(ws.id, doc_svc, pdf_svc, idx_svc, fname, pages)

            total_vectors = vs.count_workspace_vectors(ws.id)
            self.assertGreaterEqual(total_vectors, 20)

            t0 = perf_counter()
            res = search_svc.search(ws.id, "How are uploaded PDF files parsed by page?", top_k=5)
            elapsed_ms = (perf_counter() - t0) * 1000.0

            self.assertGreaterEqual(res.returned_count, 1)
            self.assertEqual(res.matches[0].document_name, "parsing.pdf")
            self.assertLess(elapsed_ms, 2000.0)

    def test_semantic_search_ui_works_without_gemini_key_and_opens_original_doc(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            settings, _, db, vs, doc_svc, pdf_svc, emb_svc, idx_svc, _ = (
                self._create_workspace_stack(tmp_path, gemini_key="")
            )
            auth = AuthService(db, session_secret=settings.auth_secret_key)
            user = auth.register_user("searchuser", "search@example.com", "SearchPass123!")
            user_ws = db.ensure_user_workspace(user.id, name=f"{user.display_name}'s Workspace")
            token = auth.login("searchuser", "SearchPass123!").token
            pdf_doc = doc_svc.upload_document(
                user_ws.id,
                "manual_guide.pdf",
                _build_pdf_bytes(["Page one describes NEXORA semantic search over local ChromaDB chunks."]),
                user_id=user.id,
            )
            pdf_svc.process_document(user_ws.id, pdf_doc.id, user_id=user.id)
            idx_svc.index_document(user_ws.id, pdf_doc.id, user_id=user.id)
            doc = db.get_document_by_id(user_ws.id, pdf_doc.id, user_id=user.id)
            assert doc is not None

            with patch("config.settings.get_settings", return_value=settings), patch(
                "app.get_settings", return_value=settings
            ), patch.object(
                EmbeddingService, "_load_model", return_value=emb_svc._model
            ):
                reset_settings_cache()
                app = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
                app.session_state[AUTH_SESSION_TOKEN_KEY] = token
                app.session_state[NAV_STATE_KEY] = "Ask My Documents"
                app = app.run(timeout=15)
                self.assertFalse(app.exception)

                q_box = next(
                    t for t in app.text_input if t.key == "semantic_search_query_input"
                )
                q_box.set_value("semantic search local ChromaDB chunks")
                search_btn = next(b for b in app.button if b.label == "Search Documents")
                app = search_btn.click().run(timeout=15)
                self.assertFalse(app.exception)
                self.assertEqual(len(app.error), 0)

                # Result displays document name, page, chunk ID, and similarity explanation.
                self.assertTrue(
                    any("manual_guide.pdf" in m.value and "Page 1" in m.value for m in app.markdown)
                )
                self.assertTrue(any(doc.document_uid in c.value for c in app.caption))
                self.assertTrue(
                    any("cosine similarity" in c.value.lower() for c in app.caption)
                )

                # Inspect Page 1 toggle safely displays original extracted page text.
                inspect_toggle = next(
                    t for t in app.toggle if t.key.startswith("search_r1_")
                )
                inspect_toggle.set_value(True)
                app = app.run(timeout=15)
                self.assertFalse(app.exception)
                self.assertTrue(
                    any("NEXORA semantic search" in txt.value for txt in app.text)
                )

                # Empty/invalid search clears previous result and shows error cleanly.
                next(
                    t for t in app.text_input if t.key == "semantic_search_query_input"
                ).set_value("   ")
                next(b for b in app.button if b.label == "Search Documents").click()
                app = app.run(timeout=15)
                self.assertFalse(app.exception)
                self.assertEqual(len(app.error), 1)
                self.assertNotIn("nexora_semantic_search_result", app.session_state)
                reset_settings_cache()


if __name__ == "__main__":
    unittest.main()
