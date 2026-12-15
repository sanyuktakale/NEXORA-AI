"""Automated tests for Cycle 9 Retrieval-Augmented Generation (RAG) pipeline and UI."""

from __future__ import annotations

import io
import math
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from google.genai import errors as genai_errors
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from streamlit.testing.v1 import AppTest

from components.navigation import NAV_STATE_KEY
from components.pages.auth import AUTH_SESSION_TOKEN_KEY
from config.settings import PROJECT_ROOT, Settings, reset_settings_cache
from database.sqlite_manager import SQLiteManager
from database.vector_store import VectorStoreError, VectorStoreManager
from services.ai_service import AIConfigurationError, AIProviderError, AIService
from services.auth_service import AuthService
from services.chunking_service import TextChunker
from services.document_service import DocumentService
from services.embedding_service import DEFAULT_EMBEDDING_DIMENSION, DEFAULT_EMBEDDING_MODEL, EmbeddingService
from services.indexing_service import VectorIndexingService
from services.pdf_service import PDFProcessingService
from services.rag_service import (
    INSUFFICIENT_CONTEXT_MESSAGE,
    RAGError,
    RAGResult,
    RAGRetrievalError,
    RAGService,
    RAGValidationError,
)
from services.workspace_service import WorkspaceService


class _KeywordAwareFakeEmbeddingModel:
    """Deterministic 384D embedder mapping domain keywords to orthogonal dimensions."""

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
        keyword_buckets = {
            "sqlite": 0,
            "database": 0,
            "persistence": 0,
            "budget": 1,
            "quarterly": 1,
            "revenue": 1,
            "chromadb": 2,
            "vector": 2,
            "sourdough": 3,
            "cookie": 3,
        }
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self._dimension
            lower = text.lower()
            matched = False
            for kw, bucket in keyword_buckets.items():
                if kw in lower:
                    vec[bucket] += 10.0
                    matched = True
            if not matched:
                vec[10] = 1.0
            for idx, byte in enumerate(text.encode("utf-8")):
                vec[20 + (idx + byte) % (self._dimension - 20)] += 0.05
            if normalize_embeddings:
                norm = math.sqrt(sum(v * v for v in vec)) or 1.0
                vec = [v / norm for v in vec]
            vectors.append(vec)
        return vectors


class _RecordingGeminiModels:
    """Fake Gemini `models` API capturing prompts/system instructions cleanly."""

    def __init__(self, reply_fn=None, error: Exception | None = None) -> None:
        self.calls: list[dict[str, object]] = []
        self._reply_fn = reply_fn
        self._error = error

    def generate_content(self, *, model, contents, config):
        self.calls.append(
            {
                "model": model,
                "contents": contents,
                "config": config,
            }
        )
        if self._error is not None:
            raise self._error
        prompt_text = contents[0].parts[0].text
        sys_inst = getattr(config, "system_instruction", "")
        if self._reply_fn is not None:
            text = self._reply_fn(prompt_text, sys_inst)
        else:
            text = "Grounded answer [Source 1]."
        return SimpleNamespace(text=text)

    def list(self):
        return []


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


class TestRAGPipeline(unittest.TestCase):
    """Verify Cycle 9 RAG retrieval, scoping, grounding, source metadata, and errors."""

    def _setup_workspace(
        self,
        tmp_path: Path,
        *,
        gemini_key: str = "fake-review-key-12345",
        fake_models: _RecordingGeminiModels | None = None,
        embedding_model: object | None = None,
        default_top_k: int = 5,
        max_context_chars: int = 6000,
    ):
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
            chunk_size=140,
            chunk_overlap=25,
            rag_top_k=default_top_k,
            gemini_api_key=gemini_key,
        )
        ws_svc = WorkspaceService(settings)
        ws = ws_svc.initialize_workspace()
        db = ws_svc.sqlite_manager
        vs = ws_svc.vector_store
        doc_svc = DocumentService(db, settings.data_dir / "documents", vector_store=vs)
        pdf_svc = PDFProcessingService(db, doc_svc)
        chunker = TextChunker(chunk_size=140, chunk_overlap=25)
        emb_svc = EmbeddingService(
            model_name=settings.embedding_model,
            model=embedding_model or _KeywordAwareFakeEmbeddingModel(),
        )
        idx_svc = VectorIndexingService(db, vs, chunker, emb_svc)
        fake_client = SimpleNamespace(models=fake_models or _RecordingGeminiModels())
        ai_svc = AIService(settings, client=fake_client if gemini_key else None)
        rag_svc = RAGService(
            db,
            vs,
            emb_svc,
            ai_svc,
            default_top_k=default_top_k,
            max_context_chars=max_context_chars,
        )
        return ws, db, vs, doc_svc, pdf_svc, idx_svc, emb_svc, ai_svc, rag_svc, fake_client

    def _upload_process_index(
        self,
        ws_id: int,
        doc_svc: DocumentService,
        pdf_svc: PDFProcessingService,
        idx_svc: VectorIndexingService,
        filename: str,
        pages: list[str],
    ):
        doc = doc_svc.upload_document(ws_id, filename, _build_pdf_bytes(pages))
        pdf_res = pdf_svc.process_document(ws_id, doc.id)
        self.assertEqual(pdf_res.status, "processed")
        idx_res = idx_svc.index_document(ws_id, doc.id)
        self.assertEqual(idx_res.status, "indexed")
        return idx_res.document

    def test_answers_question_found_in_document_and_returns_separate_source_metadata(self) -> None:
        def _fake_reply(prompt_text: str, sys_inst: str) -> str:
            self.assertIn("architecture.pdf", prompt_text)
            self.assertIn("Page: 2", prompt_text)
            self.assertIn("ChromaDB", prompt_text)
            self.assertIn("invent facts, citations", sys_inst.lower())
            return "NEXORA stores local workspace tables in SQLite and vectors in ChromaDB [Source 1]."

        models = _RecordingGeminiModels(reply_fn=_fake_reply)
        with tempfile.TemporaryDirectory() as tmp:
            ws, db, vs, doc_svc, pdf_svc, idx_svc, emb_svc, ai_svc, rag_svc, _ = (
                self._setup_workspace(Path(tmp), fake_models=models)
            )
            doc = self._upload_process_index(
                ws.id,
                doc_svc,
                pdf_svc,
                idx_svc,
                "architecture.pdf",
                [
                    "Frontend overview uses Streamlit multipage sidebar components.",
                    "Storage layer uses SQLite persistence and ChromaDB vector indexing.",
                ],
            )

            result = rag_svc.ask_question(
                ws.id,
                "Which database handles persistence and vectors?",
                top_k=2,
            )

            self.assertTrue(result.has_context)
            self.assertFalse(result.insufficient_context)
            self.assertIn("SQLite", result.answer)
            self.assertEqual(result.scope_type, "workspace")
            self.assertEqual(len(result.sources), 2)
            # Sources returned separately from answer with complete metadata.
            top_src = result.sources[0]
            self.assertEqual(top_src.document_id, doc.id)
            self.assertEqual(top_src.document_uid, doc.document_uid)
            self.assertEqual(top_src.filename, "architecture.pdf")
            self.assertEqual(top_src.page_number, 2)
            self.assertTrue(top_src.chunk_id.startswith(f"{doc.document_uid}_p2_c"))
            self.assertEqual(top_src.embedding_model, DEFAULT_EMBEDDING_MODEL)
            self.assertEqual(len(models.calls), 1)

    def test_empty_collection_and_invalid_inputs_handled_without_gemini_call(self) -> None:
        models = _RecordingGeminiModels()
        with tempfile.TemporaryDirectory() as tmp:
            ws, _, _, _, _, _, _, _, rag_svc, _ = self._setup_workspace(
                Path(tmp), fake_models=models
            )

            with self.assertRaises(RAGValidationError):
                rag_svc.ask_question(ws.id, "   ")
            with self.assertRaises(RAGValidationError):
                rag_svc.ask_question(ws.id, "Valid question", top_k=0)

            empty_res = rag_svc.ask_question(ws.id, "What is inside the workspace?")
            self.assertFalse(empty_res.has_context)
            self.assertTrue(empty_res.insufficient_context)
            self.assertEqual(empty_res.sources, [])
            self.assertIn("no indexed document vectors", empty_res.answer.lower())
            self.assertEqual(len(models.calls), 0)

    def test_unrelated_question_and_insufficient_evidence_report_honestly_without_fabricated_citations(self) -> None:
        models = _RecordingGeminiModels(
            reply_fn=lambda _p, _s: INSUFFICIENT_CONTEXT_MESSAGE
        )
        with tempfile.TemporaryDirectory() as tmp:
            ws, _, _, doc_svc, pdf_svc, idx_svc, _, _, rag_svc, _ = (
                self._setup_workspace(Path(tmp), fake_models=models)
            )
            doc = self._upload_process_index(
                ws.id,
                doc_svc,
                pdf_svc,
                idx_svc,
                "python_notes.pdf",
                ["Python sqlite3 handles relational database queries locally."],
            )

            unrelated = rag_svc.ask_question(
                ws.id,
                "What temperature should I bake sourdough cookies at?",
            )
            self.assertTrue(unrelated.has_context)
            self.assertTrue(unrelated.insufficient_context)
            self.assertIn("do not contain enough information", unrelated.answer.lower())
            # No fabricated citations in answer; retrieved sources only match real doc/page 1.
            self.assertNotIn("Page 99", unrelated.answer)
            self.assertEqual(len(unrelated.sources), 1)
            self.assertEqual(unrelated.sources[0].filename, "python_notes.pdf")
            self.assertEqual(unrelated.sources[0].document_uid, doc.document_uid)
            self.assertEqual(unrelated.sources[0].page_number, 1)

    def test_multiple_documents_and_document_specific_scope_isolation(self) -> None:
        def _echo_context_reply(prompt_text: str, _s: str) -> str:
            if "budget.pdf" in prompt_text and "architecture.pdf" not in prompt_text:
                return "From budget.pdf: quarterly budget target is 50000 [Source 1]."
            if "architecture.pdf" in prompt_text:
                return "From architecture.pdf: vector retrieval uses ChromaDB [Source 1]."
            return INSUFFICIENT_CONTEXT_MESSAGE

        models = _RecordingGeminiModels(reply_fn=_echo_context_reply)
        with tempfile.TemporaryDirectory() as tmp:
            ws, _, _, doc_svc, pdf_svc, idx_svc, _, _, rag_svc, _ = (
                self._setup_workspace(Path(tmp), fake_models=models)
            )
            arch_doc = self._upload_process_index(
                ws.id,
                doc_svc,
                pdf_svc,
                idx_svc,
                "architecture.pdf",
                ["Vector retrieval and cosine embeddings use ChromaDB."],
            )
            budget_doc = self._upload_process_index(
                ws.id,
                doc_svc,
                pdf_svc,
                idx_svc,
                "budget.pdf",
                ["Quarterly budget revenue projection is 50000 USD."],
            )

            # Workspace-wide query picks budget.pdf for budget question.
            res_budget = rag_svc.ask_question(
                ws.id, "What is the quarterly budget?", top_k=1
            )
            self.assertEqual(res_budget.sources[0].document_uid, budget_doc.document_uid)
            self.assertIn("50000", res_budget.answer)

            # Document-specific scope restricted strictly to budget_doc even when asking about ChromaDB.
            res_scoped = rag_svc.ask_question(
                ws.id,
                "Does ChromaDB handle vector retrieval?",
                document_id=budget_doc.id,
                top_k=3,
            )
            self.assertEqual(res_scoped.scope_type, "document")
            self.assertIn("Restricted to selected document: budget.pdf", res_scoped.scope_label)
            self.assertEqual(res_scoped.scoped_document_ids, [budget_doc.id])
            self.assertEqual(res_scoped.scoped_document_uids, [budget_doc.document_uid])
            self.assertTrue(
                all(src.document_uid == budget_doc.document_uid for src in res_scoped.sources)
            )
            self.assertFalse(
                any(src.document_uid == arch_doc.document_uid for src in res_scoped.sources)
            )
            self.assertIn("Restricted to selected document: budget.pdf", models.calls[-1]["contents"][0].parts[0].text)

            with self.assertRaises(RAGValidationError):
                rag_svc.ask_question(ws.id, "Hello?", document_id=99999)

    def test_workspace_filtering_isolates_retrieval_across_workspaces(self) -> None:
        models = _RecordingGeminiModels(
            reply_fn=lambda p, _s: (
                "Workspace two answer [Source 1]."
                if "Workspace two telemetry" in p
                else INSUFFICIENT_CONTEXT_MESSAGE
            )
        )
        with tempfile.TemporaryDirectory() as tmp:
            ws1, db, vs, doc_svc, pdf_svc, idx_svc, emb_svc, _, rag_svc, _ = (
                self._setup_workspace(Path(tmp), fake_models=models)
            )
            ws2 = db.create_workspace("workspace_two", "Second Workspace")

            # Index confidential SQLite doc inside Workspace 1.
            self._upload_process_index(
                ws1.id,
                doc_svc,
                pdf_svc,
                idx_svc,
                "ws1_sqlite.pdf",
                ["Workspace one SQLite secret persistence architecture."],
            )
            # Querying from Workspace 2 when Workspace 2 has 0 vectors must NOT see Workspace 1.
            ws2_empty = rag_svc.ask_question(ws2.id, "What is the SQLite architecture?")
            self.assertFalse(ws2_empty.has_context)
            self.assertEqual(ws2_empty.sources, [])

            # Now index a doc inside Workspace 2 and query SQLite; only Workspace 2 chunks return.
            d2 = self._upload_process_index(
                ws2.id,
                doc_svc,
                pdf_svc,
                idx_svc,
                "ws2_notes.pdf",
                ["Workspace two telemetry metrics only."],
            )
            ws2_res = rag_svc.ask_question(ws2.id, "What is the SQLite architecture?", top_k=5)
            self.assertTrue(all(src.document_uid == d2.document_uid for src in ws2_res.sources))
            self.assertNotIn("ws1_sqlite.pdf", [src.filename for src in ws2_res.sources])

    def test_missing_gemini_key_and_api_and_retrieval_failures_handled_safely(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1) Missing API key with indexed document raises AIConfigurationError cleanly.
            ws, _, _, doc_svc, pdf_svc, idx_svc, _, _, rag_no_key, _ = (
                self._setup_workspace(Path(tmp), gemini_key="")
            )
            self._upload_process_index(
                ws.id, doc_svc, pdf_svc, idx_svc, "facts.pdf", ["SQLite stores workspace data."]
            )
            with self.assertRaises(AIConfigurationError):
                rag_no_key.ask_question(ws.id, "What stores workspace data?")

        with tempfile.TemporaryDirectory() as tmp:
            # 2) API error (e.g. HTTP 429) raises AIProviderError cleanly without secret leakage.
            api_err = genai_errors.APIError(
                429,
                {"error": {"message": "Quota exceeded for key AIzaFakeSecretValue"}},
                None,
            )
            models_err = _RecordingGeminiModels(error=api_err)
            ws, _, _, doc_svc, pdf_svc, idx_svc, _, _, rag_err, _ = (
                self._setup_workspace(Path(tmp), fake_models=models_err)
            )
            self._upload_process_index(
                ws.id, doc_svc, pdf_svc, idx_svc, "facts.pdf", ["SQLite stores workspace data."]
            )
            with self.assertRaises(AIProviderError) as ctx:
                rag_err.ask_question(ws.id, "What stores workspace data?")
            self.assertNotIn("AIzaFakeSecretValue", str(ctx.exception))

            # 3) Retrieval error converts VectorStoreError into RAGRetrievalError cleanly.
            with patch.object(
                VectorStoreManager,
                "query_similar_chunks",
                side_effect=Exception("unexpected") if False else __import__("database.vector_store", fromlist=["VectorStoreError"]).VectorStoreError("disk read error"),
            ):
                with self.assertRaises(RAGRetrievalError):
                    rag_err.ask_question(ws.id, "What stores workspace data?")

    def test_context_limit_caps_total_retrieved_characters(self) -> None:
        models = _RecordingGeminiModels(reply_fn=lambda _p, _s: "Bounded context answer [Source 1].")
        with tempfile.TemporaryDirectory() as tmp:
            ws, _, _, doc_svc, pdf_svc, idx_svc, _, _, rag_svc, _ = (
                self._setup_workspace(
                    Path(tmp),
                    fake_models=models,
                    max_context_chars=210,
                )
            )
            self._upload_process_index(
                ws.id,
                doc_svc,
                pdf_svc,
                idx_svc,
                "long.pdf",
                [
                    "SQLite persistence chunk one with important details. " * 3,
                    "SQLite persistence chunk two on page two with details. " * 3,
                    "SQLite persistence chunk three on page three details. " * 3,
                ],
            )

            res = rag_svc.ask_question(ws.id, "How does SQLite work?", top_k=5)
            self.assertLessEqual(res.context_char_count, 210)
            self.assertGreaterEqual(len(res.sources), 1)
            self.assertLess(len(res.sources), 5)

    def test_real_all_minilm_l6_v2_and_chromadb_retrieval_pipeline(self) -> None:
        emb_real = EmbeddingService(model_name=DEFAULT_EMBEDDING_MODEL, local_files_only=True)
        try:
            emb_real.embed_text("warm check")
        except Exception as exc:
            self.skipTest(f"Local Hugging Face cache unavailable: {exc}")

        models = _RecordingGeminiModels(
            reply_fn=lambda p, _s: (
                "ChromaDB stores dense 384D embeddings [Source 1]."
                if "ChromaDB" in p
                else INSUFFICIENT_CONTEXT_MESSAGE
            )
        )
        with tempfile.TemporaryDirectory() as tmp:
            ws, _, _, doc_svc, pdf_svc, idx_svc, _, _, rag_svc, _ = (
                self._setup_workspace(
                    Path(tmp),
                    fake_models=models,
                    embedding_model=emb_real._model,
                )
            )
            doc = self._upload_process_index(
                ws.id,
                doc_svc,
                pdf_svc,
                idx_svc,
                "vector_guide.pdf",
                [
                    "Bananas and mangoes are tropical fruits rich in vitamins.",
                    "ChromaDB persists dense 384-dimensional vector embeddings locally.",
                ],
            )
            res = rag_svc.ask_question(ws.id, "Where are dense vector embeddings persisted?", top_k=1)
            self.assertTrue(res.has_context)
            self.assertEqual(len(res.sources), 1)
            self.assertEqual(res.sources[0].document_uid, doc.document_uid)
            self.assertEqual(res.sources[0].page_number, 2)
            self.assertIn("ChromaDB", res.answer)

    def test_ask_documents_apptest_ui_and_ai_chat_isolation(self) -> None:
        models = _RecordingGeminiModels(
            reply_fn=lambda _p, _s: "SQLite stores workspace metadata [Source 1]."
        )
        fake_embed_model = _KeywordAwareFakeEmbeddingModel()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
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
                chunk_size=140,
                chunk_overlap=25,
                rag_top_k=5,
                gemini_api_key="test-ui-key-abc",
            )
            ws_svc = WorkspaceService(settings)
            ws_svc.initialize_storage()
            auth_svc = AuthService(ws_svc.sqlite_manager, session_secret=settings.auth_secret_key)
            user = auth_svc.register_user("raguser1", "rag1@example.com", "RagPass123!")
            ws = ws_svc.ensure_user_workspace(user.id, display_name=user.display_name)
            token = auth_svc.login("raguser1", "RagPass123!").token
            doc_svc = DocumentService(
                ws_svc.sqlite_manager,
                settings.data_dir / "documents",
                vector_store=ws_svc.vector_store,
            )
            pdf_svc = PDFProcessingService(ws_svc.sqlite_manager, doc_svc)
            idx_svc = VectorIndexingService(
                ws_svc.sqlite_manager,
                ws_svc.vector_store,
                TextChunker(chunk_size=140, chunk_overlap=25),
                EmbeddingService(model_name=DEFAULT_EMBEDDING_MODEL, model=fake_embed_model),
            )
            pdf_doc = doc_svc.upload_document(
                ws.id,
                "workspace.pdf",
                _build_pdf_bytes(["SQLite stores workspace metadata reliably across restarts."]),
                user_id=user.id,
            )
            pdf_svc.process_document(ws.id, pdf_doc.id, user_id=user.id)
            idx_svc.index_document(ws.id, pdf_doc.id, user_id=user.id)
            doc = ws_svc.sqlite_manager.get_document_by_id(ws.id, pdf_doc.id, user_id=user.id)
            assert doc is not None

            fake_client = SimpleNamespace(models=models)
            with patch("config.settings.get_settings", return_value=settings), patch(
                "app.get_settings", return_value=settings
            ), patch.object(
                EmbeddingService, "_load_model", return_value=fake_embed_model
            ), patch.object(
                AIService, "_get_client", return_value=fake_client
            ):
                reset_settings_cache()
                app = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
                app.session_state[AUTH_SESSION_TOKEN_KEY] = token
                app.session_state[NAV_STATE_KEY] = "Ask My Documents"
                app = app.run(timeout=15)
                self.assertFalse(app.exception)

                q_input = next(t for t in app.text_input if t.key == "ask_docs_question_input")
                q_input.set_value("Where is workspace metadata stored?")
                ask_btn = next(b for b in app.button if b.label == "Ask My Documents")
                app = ask_btn.click().run(timeout=15)
                self.assertFalse(app.exception)

                self.assertTrue(
                    any("SQLite stores workspace metadata" in m.value for m in app.markdown)
                )
                self.assertTrue(
                    any("workspace.pdf" in e.label and "Page 1" in e.label for e in app.expander)
                )
                self.assertTrue(
                    any(doc.document_uid in c.value for c in app.caption)
                )

                # Confirm AI Chat remains a separate working view.
                app.sidebar.radio[0].set_value("AI Chat")
                app = app.run(timeout=15)
                self.assertFalse(app.exception)
                self.assertTrue(
                    any(
                        "AI Chat" in h.value
                        for h in list(app.subheader) + list(app.header) + list(app.markdown)
                    )
                )
                reset_settings_cache()

    def test_ask_documents_ui_clears_stale_answer_across_success_and_failure_flows(
        self,
    ) -> None:
        fake_embed_model = _KeywordAwareFakeEmbeddingModel()

        class _SequencedModels:
            def __init__(self) -> None:
                self.turn = 0

            def generate_content(self, *, model, contents, config):
                self.turn += 1
                if self.turn == 1:
                    return SimpleNamespace(text="First grounded answer [Source 1].")
                if self.turn == 2:
                    return SimpleNamespace(text="Second grounded answer [Source 1].")
                if self.turn == 3:
                    raise genai_errors.ClientError(
                        429,
                        {"error": {"message": "Rate limit exceeded"}},
                        None,
                    )
                return SimpleNamespace(text="Recovered grounded answer [Source 1].")

            def list(self):
                return []

        sequenced_models = _SequencedModels()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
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
                chunk_size=140,
                chunk_overlap=25,
                rag_top_k=5,
                gemini_api_key="test-ui-key-seq",
            )
            ws_svc = WorkspaceService(settings)
            ws_svc.initialize_storage()
            auth_svc = AuthService(ws_svc.sqlite_manager, session_secret=settings.auth_secret_key)
            user = auth_svc.register_user("raguser2", "rag2@example.com", "RagPass123!")
            ws = ws_svc.ensure_user_workspace(user.id, display_name=user.display_name)
            token = auth_svc.login("raguser2", "RagPass123!").token
            doc_svc = DocumentService(
                ws_svc.sqlite_manager,
                settings.data_dir / "documents",
                vector_store=ws_svc.vector_store,
            )
            pdf_svc = PDFProcessingService(ws_svc.sqlite_manager, doc_svc)
            idx_svc = VectorIndexingService(
                ws_svc.sqlite_manager,
                ws_svc.vector_store,
                TextChunker(chunk_size=140, chunk_overlap=25),
                EmbeddingService(model_name=DEFAULT_EMBEDDING_MODEL, model=fake_embed_model),
            )
            pdf_doc = doc_svc.upload_document(
                ws.id,
                "seq_guide.pdf",
                _build_pdf_bytes(["SQLite stores workspace state reliably."]),
                user_id=user.id,
            )
            pdf_svc.process_document(ws.id, pdf_doc.id, user_id=user.id)
            idx_svc.index_document(ws.id, pdf_doc.id, user_id=user.id)
            doc = ws_svc.sqlite_manager.get_document_by_id(ws.id, pdf_doc.id, user_id=user.id)
            assert doc is not None
            fake_client = SimpleNamespace(models=sequenced_models)
            saved_chat = [{"role": "user", "content": "Preserve me"}]

            with patch("config.settings.get_settings", return_value=settings), patch(
                "app.get_settings", return_value=settings
            ), patch.object(
                EmbeddingService, "_load_model", return_value=fake_embed_model
            ), patch.object(
                AIService, "_get_client", return_value=fake_client
            ):
                reset_settings_cache()
                app = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
                app.session_state[AUTH_SESSION_TOKEN_KEY] = token
                app.session_state[NAV_STATE_KEY] = "Ask My Documents"
                app.session_state["nexora_ai_chat_history"] = list(saved_chat)
                app = app.run(timeout=15)
                self.assertFalse(app.exception)
                # No stale/mismatch warnings on valid indexed document.
                self.assertEqual(len(app.warning), 0)

                scope_box = next(s for s in app.selectbox if s.key == "ask_docs_scope_select")
                doc_option = next(opt for opt in scope_box.options if doc.document_uid in opt)
                scope_box.set_value(doc_option)
                top_k_slider = next(s for s in app.slider if s.key == "ask_docs_top_k")
                top_k_slider.set_value(3)

                # A: Success -> Success
                next(t for t in app.text_input if t.key == "ask_docs_question_input").set_value("First question?")
                next(b for b in app.button if b.label == "Ask My Documents").click()
                app = app.run(timeout=15)
                self.assertFalse(app.exception)
                self.assertEqual(len(app.error), 0)
                self.assertTrue(any("First grounded answer" in m.value for m in app.markdown))

                next(t for t in app.text_input if t.key == "ask_docs_question_input").set_value("Second question?")
                next(b for b in app.button if b.label == "Ask My Documents").click()
                app = app.run(timeout=15)
                self.assertFalse(app.exception)
                self.assertEqual(len(app.error), 0)
                self.assertFalse(any("First grounded answer" in m.value for m in app.markdown))
                self.assertTrue(any("Second grounded answer" in m.value for m in app.markdown))

                # B: Success -> Failed (AIServiceError): stale answer and sources must be cleared!
                next(t for t in app.text_input if t.key == "ask_docs_question_input").set_value("Failing question?")
                next(b for b in app.button if b.label == "Ask My Documents").click()
                app = app.run(timeout=15)
                self.assertFalse(app.exception)
                self.assertEqual(len(app.error), 1)
                self.assertIn("quota", app.error[0].value.lower())
                self.assertNotIn("nexora_rag_last_result", app.session_state)
                self.assertFalse(any("Second grounded answer" in m.value for m in app.markdown))
                self.assertFalse(any("seq_guide.pdf" in e.label for e in app.expander))
                # Unrelated chat history and selected scope/top-k remain intact.
                self.assertEqual(app.session_state["nexora_ai_chat_history"], saved_chat)
                self.assertEqual(
                    next(s for s in app.selectbox if s.key == "ask_docs_scope_select").value,
                    doc_option,
                )
                self.assertEqual(next(s for s in app.slider if s.key == "ask_docs_top_k").value, 3)

                # C: Failed -> Success: previous error clears and new answer renders.
                next(t for t in app.text_input if t.key == "ask_docs_question_input").set_value("Recovered question?")
                next(b for b in app.button if b.label == "Ask My Documents").click()
                app = app.run(timeout=15)
                self.assertFalse(app.exception)
                self.assertEqual(len(app.error), 0)
                self.assertTrue(any("Recovered grounded answer" in m.value for m in app.markdown))

                # D: Simulated RAGRetrievalError clears previous recovered answer cleanly.
                with patch.object(
                    VectorStoreManager,
                    "query_similar_chunks",
                    side_effect=VectorStoreError("ChromaDB retrieval error"),
                ):
                    next(t for t in app.text_input if t.key == "ask_docs_question_input").set_value("Retrieval fail?")
                    next(b for b in app.button if b.label == "Ask My Documents").click()
                    app = app.run(timeout=15)
                self.assertFalse(app.exception)
                self.assertEqual(len(app.error), 1)
                self.assertIn("retrieve document chunks", app.error[0].value.lower())
                self.assertNotIn("nexora_rag_last_result", app.session_state)
                self.assertFalse(any("Recovered grounded answer" in m.value for m in app.markdown))
                reset_settings_cache()

    def test_ask_documents_ui_missing_key_and_stale_index_warnings(self) -> None:
        fake_embed_model = _KeywordAwareFakeEmbeddingModel()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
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
                chunk_size=140,
                chunk_overlap=25,
                rag_top_k=5,
                gemini_api_key="",
            )
            ws_svc = WorkspaceService(settings)
            ws_svc.initialize_storage()
            auth_svc = AuthService(ws_svc.sqlite_manager, session_secret=settings.auth_secret_key)
            user = auth_svc.register_user("raguser3", "rag3@example.com", "RagPass123!")
            ws = ws_svc.ensure_user_workspace(user.id, display_name=user.display_name)
            token = auth_svc.login("raguser3", "RagPass123!").token
            doc_svc = DocumentService(
                ws_svc.sqlite_manager,
                settings.data_dir / "documents",
                vector_store=ws_svc.vector_store,
            )
            pdf_svc = PDFProcessingService(ws_svc.sqlite_manager, doc_svc)
            idx_svc = VectorIndexingService(
                ws_svc.sqlite_manager,
                ws_svc.vector_store,
                TextChunker(chunk_size=140, chunk_overlap=25),
                EmbeddingService(model_name=DEFAULT_EMBEDDING_MODEL, model=fake_embed_model),
            )
            pdf_doc = doc_svc.upload_document(
                ws.id,
                "stale_check.pdf",
                _build_pdf_bytes(["SQLite stores workspace state reliably."]),
                user_id=user.id,
            )
            pdf_svc.process_document(ws.id, pdf_doc.id, user_id=user.id)
            idx_svc.index_document(ws.id, pdf_doc.id, user_id=user.id)
            doc = ws_svc.sqlite_manager.get_document_by_id(ws.id, pdf_doc.id, user_id=user.id)
            assert doc is not None
            # Mark vectors stale via updated extraction so warning logic is exercised.
            ws_svc.sqlite_manager.save_document_extraction(
                workspace_id=ws.id,
                document_id=doc.id,
                document_uid=doc.document_uid,
                processed_hash="updated_hash",
                pages=[(1, "SQLite updated text.")],
                total_page_count=1,
                user_id=user.id,
            )
            # Also simulate mismatched stored embedding model metadata.
            ws_svc.sqlite_manager.save_document_indexing_status(
                ws.id,
                doc.id,
                vector_status="stale",
                vector_chunk_count=doc.vector_chunk_count,
                indexed_hash=doc.indexed_hash,
                embedding_model="legacy-other-model",
                user_id=user.id,
            )

            with patch("config.settings.get_settings", return_value=settings), patch(
                "app.get_settings", return_value=settings
            ), patch.object(
                EmbeddingService, "_load_model", return_value=fake_embed_model
            ):
                reset_settings_cache()
                app = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
                app.session_state[AUTH_SESSION_TOKEN_KEY] = token
                app.session_state[NAV_STATE_KEY] = "Ask My Documents"
                # Seed a stale previous RAGResult to confirm missing-key submission clears it.
                app.session_state["nexora_rag_last_result"] = RAGResult(
                    question="Old question?",
                    answer="Previous cached answer that must disappear.",
                    sources=[],
                    scope_type="workspace",
                    scope_label="All indexed documents in active workspace",
                    scoped_document_ids=[],
                    scoped_document_uids=[],
                    top_k=5,
                    retrieved_count=0,
                    context_char_count=0,
                    model="gemini-2.5-flash",
                    has_context=True,
                    insufficient_context=False,
                )
                app = app.run(timeout=15)
                self.assertFalse(app.exception)
                self.assertTrue(
                    any("Previous cached answer" in m.value for m in app.markdown)
                )
                warnings_text = " ".join(w.value.lower() for w in app.warning)
                self.assertIn("gemini api key is not configured", warnings_text)
                self.assertIn("outdated", warnings_text)
                self.assertIn("mismatch", warnings_text)

                next(t for t in app.text_input if t.key == "ask_docs_question_input").set_value("Any answer?")
                next(b for b in app.button if b.label == "Ask My Documents").click()
                app = app.run(timeout=15)
                self.assertFalse(app.exception)
                self.assertEqual(len(app.error), 1)
                self.assertIn("gemini api key is missing", app.error[0].value.lower())
                self.assertNotIn("nexora_rag_last_result", app.session_state)
                self.assertFalse(
                    any("Previous cached answer" in m.value for m in app.markdown)
                )
                reset_settings_cache()


if __name__ == "__main__":
    unittest.main()
