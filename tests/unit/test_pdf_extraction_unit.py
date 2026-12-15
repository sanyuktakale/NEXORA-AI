"""Modular pytest unit tests for Cycle 7 PDF text extraction service."""

from __future__ import annotations

from hashlib import sha256
import pytest

from config.settings import Settings
from database.sqlite_manager import SQLiteManager
from services.document_service import DocumentService
from services.pdf_service import (
    PDFProcessingError,
    PDFProcessingService,
    normalize_extracted_text,
)

pytestmark = pytest.mark.unit


def test_multipage_extraction_reprocessing_skip_and_force_refresh(
    sqlite_manager: SQLiteManager,
    isolated_settings: Settings,
    authenticated_users: dict,
    sample_pdf_factory,
) -> None:
    alice = authenticated_users["alice"]
    ws_alice = authenticated_users["ws_alice"]
    doc_svc = DocumentService(sqlite_manager, isolated_settings.data_dir / "documents")
    pdf_svc = PDFProcessingService(sqlite_manager, doc_svc)

    pdf_bytes = sample_pdf_factory(["Page one architecture.", "Page two storage."])
    orig_hash = sha256(pdf_bytes).hexdigest()
    doc = doc_svc.upload_document(ws_alice.id, "guide.pdf", pdf_bytes, user_id=alice.id)

    res1 = pdf_svc.process_document(ws_alice.id, doc.id, user_id=alice.id)
    assert res1.status == "processed"
    assert res1.skipped is False
    assert res1.total_pages == 2
    assert [p.page_number for p in res1.pages] == [1, 2]
    assert "Page one architecture." in res1.pages[0].text_content

    # Original file on disk remains unmodified
    disk_bytes = doc_svc.resolve_document_path(doc, user_id=alice.id).read_bytes()
    assert sha256(disk_bytes).hexdigest() == orig_hash

    # Second run on unchanged file skips redundant extraction
    res_skip = pdf_svc.process_document(ws_alice.id, doc.id, user_id=alice.id)
    assert res_skip.skipped is True
    assert len(res_skip.pages) == 2

    # Force reprocessing replaces cleanly without duplicate page rows
    res_force = pdf_svc.process_document(ws_alice.id, doc.id, user_id=alice.id, force=True)
    assert res_force.skipped is False
    assert len(res_force.pages) == 2


def test_scanned_no_text_corrupted_missing_and_non_pdf_handling(
    sqlite_manager: SQLiteManager,
    isolated_settings: Settings,
    authenticated_users: dict,
    sample_pdf_factory,
) -> None:
    alice = authenticated_users["alice"]
    ws_alice = authenticated_users["ws_alice"]
    doc_svc = DocumentService(sqlite_manager, isolated_settings.data_dir / "documents")
    pdf_svc = PDFProcessingService(sqlite_manager, doc_svc)

    blank_doc = doc_svc.upload_document(
        ws_alice.id, "scanned.pdf", sample_pdf_factory([""]), user_id=alice.id
    )
    blank_res = pdf_svc.process_document(ws_alice.id, blank_doc.id, user_id=alice.id)
    assert blank_res.status == "no_text"
    assert "ocr" in blank_res.message.lower()

    corrupt_doc = doc_svc.upload_document(
        ws_alice.id, "broken.pdf", b"%PDF-1.4\nnot-a-valid-body", user_id=alice.id
    )
    corrupt_res = pdf_svc.process_document(ws_alice.id, corrupt_doc.id, user_id=alice.id)
    assert corrupt_res.status == "failed"
    assert corrupt_res.document.processing_error

    missing_doc = doc_svc.upload_document(
        ws_alice.id, "deleted_from_disk.pdf", sample_pdf_factory(["Hi"]), user_id=alice.id
    )
    doc_svc.resolve_document_path(missing_doc, user_id=alice.id).unlink()
    missing_res = pdf_svc.process_document(ws_alice.id, missing_doc.id, user_id=alice.id)
    assert missing_res.status == "failed"

    txt_doc = doc_svc.upload_document(
        ws_alice.id, "readme.txt", b"Plain text", user_id=alice.id
    )
    with pytest.raises(PDFProcessingError):
        pdf_svc.process_document(ws_alice.id, txt_doc.id, user_id=alice.id)


def test_whitespace_normalization_preserves_paragraphs() -> None:
    raw = "Line   one   text\r\nLine two\n\n\n   Next   paragraph\twords  "
    cleaned = normalize_extracted_text(raw)
    assert "Line one text" in cleaned
    assert "\n\nNext paragraph words" in cleaned
