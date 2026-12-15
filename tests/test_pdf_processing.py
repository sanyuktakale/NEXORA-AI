"""Cycle 7 tests for PDF text extraction, validation, persistence, and UI integration."""

from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from streamlit.testing.v1 import AppTest

from components.navigation import NAV_STATE_KEY
from components.pages.auth import AUTH_SESSION_TOKEN_KEY
from config.settings import Settings, reset_settings_cache
from database.sqlite_manager import SQLiteManager
from services.auth_service import AuthService
from services.document_service import DocumentService
from services.pdf_service import (
    MAX_PDF_PAGES,
    PDFProcessingError,
    PDFProcessingService,
    normalize_extracted_text,
)
from services.workspace_service import WorkspaceService


def _escape_pdf_literal(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _build_text_pdf_bytes(page_lines_list: list[list[str]]) -> bytes:
    """Create a valid multi-page PDF with real extractable text using pypdf."""
    writer = PdfWriter()
    font_dict = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_ref = writer._add_object(font_dict)

    for lines in page_lines_list:
        page = writer.add_blank_page(width=612, height=792)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
        )
        commands = ["BT", "/F1 12 Tf", "72 720 Td"]
        for index, line in enumerate(lines):
            if index > 0:
                commands.append("0 -18 Td")
            commands.append(f"({_escape_pdf_literal(line)}) Tj")
        commands.append("ET")
        stream = DecodedStreamObject()
        stream.set_data("\n".join(commands).encode("latin-1"))
        stream_ref = writer._add_object(stream)
        page[NameObject("/Contents")] = stream_ref

    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def _build_blank_pdf_bytes(page_count: int = 1) -> bytes:
    writer = PdfWriter()
    for _ in range(page_count):
        writer.add_blank_page(width=612, height=792)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def _build_empty_zero_page_pdf_bytes() -> bytes:
    writer = PdfWriter()
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def _build_encrypted_pdf_bytes(password: str = "secret123") -> bytes:
    raw = _build_text_pdf_bytes([["Confidential page text."]])
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(raw))
    writer = PdfWriter()
    for page in reader.pages:
        writer.add_page(page)
    writer.encrypt(password)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


class PDFProcessingServiceTests(unittest.TestCase):
    """Verify PDF text extraction, edge cases, persistence, and skip logic."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        root = Path(self.temp_dir.name)
        self.db_path = root / "data" / "nexora.db"
        self.docs_dir = root / "data" / "documents"
        self.settings = Settings(
            app_name="NEXORA AI",
            app_env="test",
            app_port=8501,
            data_dir=root / "data",
            assets_dir=root / "assets",
            sqlite_db_path=self.db_path,
            chroma_db_path=root / "data" / "chroma",
        )
        self.workspace_service = WorkspaceService(self.settings)
        self.workspace = self.workspace_service.initialize_workspace()
        self.sqlite_manager = self.workspace_service.sqlite_manager
        self.document_service = DocumentService(self.sqlite_manager, self.docs_dir)
        self.pdf_service = PDFProcessingService(
            self.sqlite_manager, self.document_service
        )

    def test_whitespace_normalization_preserves_paragraph_meaning(self) -> None:
        raw = "  First   line   with   spaces \r\n  second\tline  \n\n\n\n  New   paragraph\u00a0text \r\n"
        cleaned = normalize_extracted_text(raw)
        self.assertEqual(
            cleaned,
            "First line with spaces\nsecond line\n\nNew paragraph text",
        )

    def test_normal_single_page_pdf_extraction_and_unmodified_original_file(self) -> None:
        pdf_bytes = _build_text_pdf_bytes(
            [["NEXORA AI Cycle 7", "Reliable PDF text extraction."]]
        )
        original_hash = hashlib.sha256(pdf_bytes).hexdigest()
        doc = self.document_service.upload_document(
            self.workspace.id, "guide.pdf", pdf_bytes
        )

        result = self.pdf_service.process_document(self.workspace.id, doc.id)

        self.assertEqual(result.status, "processed")
        self.assertFalse(result.skipped)
        self.assertEqual(result.total_pages, 1)
        self.assertEqual(result.extracted_pages, 1)
        self.assertEqual(len(result.pages), 1)
        self.assertEqual(result.pages[0].page_number, 1)
        self.assertEqual(result.pages[0].document_id, doc.id)
        self.assertEqual(result.pages[0].document_uid, doc.document_uid)
        self.assertIn("NEXORA AI Cycle 7", result.pages[0].text_content)
        self.assertIn("Reliable PDF text extraction.", result.pages[0].text_content)
        self.assertEqual(result.document.processed_hash, original_hash)
        self.assertGreater(result.document.extracted_char_count, 0)
        self.assertTrue(result.document.processed_at)

        disk_path = self.document_service.resolve_document_path(result.document)
        disk_hash = hashlib.sha256(disk_path.read_bytes()).hexdigest()
        self.assertEqual(disk_hash, original_hash)

    def test_multipage_pdf_preserves_page_numbers_and_persists_across_restart(self) -> None:
        pdf_bytes = _build_text_pdf_bytes(
            [
                ["Chapter One Overview"],
                [],  # blank second page to verify exact page numbering 1 and 3
                ["Chapter Three Conclusion"],
            ]
        )
        doc = self.document_service.upload_document(
            self.workspace.id, "handbook.pdf", pdf_bytes
        )
        result = self.pdf_service.process_document(self.workspace.id, doc.id)

        self.assertEqual(result.status, "processed")
        self.assertEqual(result.total_pages, 3)
        self.assertEqual(result.extracted_pages, 2)
        self.assertEqual([p.page_number for p in result.pages], [1, 3])
        self.assertIn("Chapter One Overview", result.pages[0].text_content)
        self.assertIn("Chapter Three Conclusion", result.pages[1].text_content)

        # Simulate application restart with fresh managers
        restarted_db = SQLiteManager(self.db_path)
        restarted_db.initialize_database()
        restarted_docs = DocumentService(restarted_db, self.docs_dir)
        restarted_pdf = PDFProcessingService(restarted_db, restarted_docs)

        persisted_doc = restarted_docs.get_document(self.workspace.id, doc.id)
        self.assertIsNotNone(persisted_doc)
        assert persisted_doc is not None
        self.assertEqual(persisted_doc.status, "processed")
        self.assertEqual(persisted_doc.page_count, 3)
        persisted_pages = restarted_pdf.get_extracted_pages(self.workspace.id, doc.id)
        self.assertEqual([p.page_number for p in persisted_pages], [1, 3])

    def test_reprocessing_unchanged_document_skips_redundant_extraction(self) -> None:
        pdf_bytes = _build_text_pdf_bytes([["Stable document content."]])
        doc = self.document_service.upload_document(
            self.workspace.id, "stable.pdf", pdf_bytes
        )
        first = self.pdf_service.process_document(self.workspace.id, doc.id)
        second = self.pdf_service.process_document(self.workspace.id, doc.id)

        self.assertFalse(first.skipped)
        self.assertTrue(second.skipped)
        self.assertEqual(second.status, "processed")
        self.assertEqual(len(second.pages), 1)
        self.assertIn("unchanged", second.message.lower())

        forced = self.pdf_service.process_document(
            self.workspace.id, doc.id, force=True
        )
        self.assertFalse(forced.skipped)
        self.assertEqual(forced.status, "processed")

    def test_scanned_no_text_pdf_reports_ocr_not_supported(self) -> None:
        blank_pdf = _build_blank_pdf_bytes(page_count=2)
        doc = self.document_service.upload_document(
            self.workspace.id, "scanned.pdf", blank_pdf
        )
        result = self.pdf_service.process_document(self.workspace.id, doc.id)

        self.assertEqual(result.status, "no_text")
        self.assertEqual(result.pages, [])
        self.assertEqual(result.total_pages, 2)
        self.assertIn("ocr is not supported", result.message.lower())
        self.assertEqual(result.document.status, "no_text")
        self.assertIn("ocr is not supported", result.document.processing_error.lower())

        # Reprocessing unchanged scanned PDF also skips and preserves OCR limitation notice
        second = self.pdf_service.process_document(self.workspace.id, doc.id)
        self.assertTrue(second.skipped)
        self.assertEqual(second.status, "no_text")
        self.assertIn("ocr is not supported", second.message.lower())

    def test_empty_zero_byte_and_zero_page_pdfs_fail_gracefully(self) -> None:
        # Simulate a 0-byte PDF file on disk (upload rejects 0 bytes directly, so truncate stored file)
        doc_zero_bytes = self.document_service.upload_document(
            self.workspace.id,
            "empty_bytes.pdf",
            _build_text_pdf_bytes([["Temporary content"]]),
        )
        self.document_service.resolve_document_path(doc_zero_bytes).write_bytes(b"")
        res_bytes = self.pdf_service.process_document(
            self.workspace.id, doc_zero_bytes.id
        )
        self.assertEqual(res_bytes.status, "failed")
        self.assertIn("empty", res_bytes.message.lower())
        self.assertEqual(res_bytes.document.status, "failed")

        zero_page_pdf = _build_empty_zero_page_pdf_bytes()
        doc_zero_pages = self.document_service.upload_document(
            self.workspace.id, "empty_pages.pdf", zero_page_pdf
        )
        res_pages = self.pdf_service.process_document(
            self.workspace.id, doc_zero_pages.id
        )
        self.assertEqual(res_pages.status, "failed")
        self.assertIn("0 pages", res_pages.message.lower())

    def test_corrupted_pdf_fails_gracefully(self) -> None:
        doc = self.document_service.upload_document(
            self.workspace.id, "broken.pdf", b"%PDF-1.4 corrupted binary junk %%%%EOF"
        )
        result = self.pdf_service.process_document(self.workspace.id, doc.id)

        self.assertEqual(result.status, "failed")
        self.assertEqual(result.pages, [])
        self.assertIn("corrupted", result.message.lower())
        self.assertEqual(result.document.status, "failed")
        self.assertTrue(result.document.processing_error)

    def test_encrypted_pdf_fails_gracefully(self) -> None:
        encrypted_bytes = _build_encrypted_pdf_bytes("nexora-secret")
        doc = self.document_service.upload_document(
            self.workspace.id, "locked.pdf", encrypted_bytes
        )
        result = self.pdf_service.process_document(self.workspace.id, doc.id)

        self.assertEqual(result.status, "failed")
        self.assertEqual(result.pages, [])
        self.assertIn("encrypted", result.message.lower())
        self.assertEqual(result.document.status, "failed")

    def test_missing_document_file_path_fails_gracefully(self) -> None:
        pdf_bytes = _build_text_pdf_bytes([["Will be deleted from disk."]])
        doc = self.document_service.upload_document(
            self.workspace.id, "missing.pdf", pdf_bytes
        )
        disk_path = self.document_service.resolve_document_path(doc)
        disk_path.unlink()

        result = self.pdf_service.process_document(self.workspace.id, doc.id)
        self.assertEqual(result.status, "failed")
        self.assertIn("missing", result.message.lower())
        self.assertEqual(result.document.status, "failed")

    def test_page_limit_and_non_pdf_handling(self) -> None:
        three_page_pdf = _build_text_pdf_bytes([["P1"], ["P2"], ["P3"]])
        pdf_doc = self.document_service.upload_document(
            self.workspace.id, "too_long.pdf", three_page_pdf
        )
        strict_pdf_service = PDFProcessingService(
            self.sqlite_manager,
            self.document_service,
            max_pages=2,
        )
        limit_result = strict_pdf_service.process_document(
            self.workspace.id, pdf_doc.id
        )
        self.assertEqual(limit_result.status, "failed")
        self.assertIn("limit", limit_result.message.lower())

        txt_doc = self.document_service.upload_document(
            self.workspace.id, "notes.txt", b"Plain text document"
        )
        with self.assertRaises(PDFProcessingError):
            self.pdf_service.process_document(self.workspace.id, txt_doc.id)

        self.assertEqual(MAX_PDF_PAGES, 200)

    def test_documents_page_apptest_processes_pdf_and_renders_status(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = Path(tmpdir) / "data"
            db_path = data_dir / "nexora.db"
            with patch.dict(
                os.environ,
                {"DATA_DIR": str(data_dir), "SQLITE_DB_PATH": str(db_path)},
                clear=False,
            ):
                reset_settings_cache()
                settings = Settings.from_env(env_file=Path("/nonexistent/.env"))
                ws_svc = WorkspaceService(settings)
                ws_svc.initialize_storage()
                auth_svc = AuthService(ws_svc.sqlite_manager, session_secret=settings.auth_secret_key)
                user = auth_svc.register_user("pdfuser", "pdf@example.com", "PdfPass123!")
                ws = ws_svc.ensure_user_workspace(user.id, display_name=user.display_name)
                token = auth_svc.login("pdfuser", "PdfPass123!").token
                doc_svc = DocumentService(
                    ws_svc.sqlite_manager, settings.data_dir / "documents"
                )
                pdf_doc = doc_svc.upload_document(
                    ws.id,
                    "ui_sample.pdf",
                    _build_text_pdf_bytes([["AppTest Page 1 Content"]]),
                    user_id=user.id,
                )
                txt_doc = doc_svc.upload_document(
                    ws.id, "readme.txt", b"Text file stays unprocessed", user_id=user.id
                )

                app_test = AppTest.from_file(str(repo_root / "app.py"))
                app_test.session_state[AUTH_SESSION_TOKEN_KEY] = token
                app_test.session_state[NAV_STATE_KEY] = "My Documents"
                app_test.run(timeout=10)
                self.assertEqual(len(app_test.exception), 0)

                process_buttons = [
                    btn for btn in app_test.button if btn.key == f"process_doc_{pdf_doc.id}"
                ]
                self.assertEqual(len(process_buttons), 1)
                # Verify TXT files do not get a Process Document button
                txt_process_buttons = [
                    btn for btn in app_test.button if btn.key == f"process_doc_{txt_doc.id}"
                ]
                self.assertEqual(len(txt_process_buttons), 0)

                app_test = process_buttons[0].click().run(timeout=10)
                self.assertEqual(len(app_test.exception), 0)
                success_texts = [el.value for el in app_test.success]
                self.assertTrue(
                    any("Extracted text from 1 of 1 page(s)" in msg for msg in success_texts)
                )
                text_blocks = [el.value for el in app_test.text]
                self.assertTrue(
                    any("AppTest Page 1 Content" in block for block in text_blocks)
                )

                # Clicking Process Document again shows skipped info banner cleanly
                process_buttons_again = [
                    btn for btn in app_test.button if btn.key == f"process_doc_{pdf_doc.id}"
                ]
                app_test = process_buttons_again[0].click().run(timeout=10)
                self.assertEqual(len(app_test.exception), 0)
                info_texts = [el.value for el in app_test.info]
                self.assertTrue(
                    any("unchanged" in msg.lower() for msg in info_texts)
                )
                reset_settings_cache()


if __name__ == "__main__":
    unittest.main()
